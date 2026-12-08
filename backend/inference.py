"""Single-image inference for the Urdu handwriting recognition JointModel (CNN -> RoBERTa encoder -> GPT-2 decoder).

Preprocessing and decoding mirror ICPR/main_repo exactly:
  - utils/dataset.py  HWRDataset.preprocess (augment=False)
  - utils/decoding.py beam_search_decode (5 beams, length_penalty 0.6)
"""
import base64
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from transformers import GenerationConfig, GPT2Tokenizer

from model.joint_model import JointModel

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent / "weights" / "best_model_uhwr_icdar.pt"
INPUT_W, INPUT_H = 1600, 64
ATTN_BINS = 240  # attention is resampled to this many bins across the image width
# Cross-attention heads (layer, head) that track the reading position. Measured on 25
# test lines: Spearman(token index, argmax encoder step) = -0.96 / -0.97 / -0.93,
# i.e. they move right->left as the decoder writes. Other heads are diffuse.
READING_HEADS = [(2, 2), (2, 4), (2, 7)]


def pick_device():
    want = os.environ.get("DEVICE", "").lower()
    if want:
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_tokenizer():
    tok = GPT2Tokenizer.from_pretrained(str(ROOT / "vocabs" / "ved"))
    tok.bos_token = "<s>"
    tok.eos_token = "</s>"
    tok.pad_token = "<pad>"
    tok.unk_token = "<unk>"
    tok.mask_token = "<mask>"
    return tok


# ---------------------------------------------------------------- preprocessing
def model_input(gray: np.ndarray):
    """HWRDataset.preprocess(augment=False). gray: uint8 (H, W), white background.
    Returns tensor (1,1,1600,64) and the number of input rows the text occupies."""
    img = gray.astype(np.float32) / 255.0
    img = img.swapaxes(-2, -1)[..., ::-1]  # (W, H); text axis stays left->right
    target = np.ones((INPUT_W, INPUT_H), dtype=np.float32)
    scale = min(INPUT_W / img.shape[0], INPUT_H / img.shape[1])
    new_x = max(1, int(img.shape[0] * scale))
    new_y = max(1, int(img.shape[1] * scale))
    img2 = cv2.resize(img, (new_y, new_x))
    target[:new_x, :new_y] = img2
    x = torch.from_numpy(np.ascontiguousarray(1.0 - target))[None, None]
    return x, new_x


def clean_upload(gray: np.ndarray) -> np.ndarray:
    """Make a phone photo / scan look like a UHWR line image:
    flatten lighting, push background to white, crop to the ink, pad."""
    h, w = gray.shape
    # work at a sane resolution
    if max(h, w) > 2400:
        s = 2400 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = gray.shape
    # background estimate (large closing removes strokes) -> divide out shading
    k = max(15, (min(h, w) // 8) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(bg, 21 if min(h, w) > 60 else 3)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    flat = cv2.fastNlMeansDenoising(flat, None, h=7)
    # ink mask
    _, mask = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    min_area = max(6, int(h * w * 0.00002))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return flat
    pad = max(4, int(0.08 * (ys.max() - ys.min() + 1)))
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    crop = flat[y0:y1, x0:x1].astype(np.float32)
    # contrast stretch: background -> 255, ink darker
    lo = np.percentile(crop, 1)
    crop = np.clip((crop - lo) / max(1.0, 235 - lo), 0, 1) * 255
    return crop.astype(np.uint8)


def to_png_b64(gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# ---------------------------------------------------------------- model
class Recognizer:
    def __init__(self):
        self.device = pick_device()
        self.tok = get_tokenizer()
        model = JointModel(
            trans_enc_d_model=256, trans_enc_nhead=8, trans_enc_layers=3, trans_enc_ff_dim=1024,
            tokenizer=self.tok, trans_dec_d_model=256, trans_dec_nhead=8, trans_dec_layers=3,
            trans_dec_n_positions=512, freeze_decoder=False, decoder_path=None,
        )
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        self.gen_config = GenerationConfig(
            max_length=256, num_beams=5, length_penalty=0.6, early_stopping=True,
            no_repeat_ngram_size=0, bos_token_id=self.tok.bos_token_id,
            eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id, use_cache=True,
        )
        self.lock = threading.Lock()

    @torch.no_grad()
    def encode(self, x):
        m = self.model
        return m.transformer_encoder(m.projection(m.cnn_encoder(x.to(self.device))))

    @torch.no_grad()
    def recognize(self, gray: np.ndarray, with_attention=True):
        t0 = time.perf_counter()
        x, text_rows = model_input(gray)
        with self.lock:
            enc = self.encode(x)
            out = self.model.transformer_decoder.generate(
                inputs=None, encoder_hidden_states=enc, generation_config=self.gen_config)
            seq = out[0].tolist()
            text = self.tok.decode(seq, skip_special_tokens=True).strip()
            latency = (time.perf_counter() - t0) * 1000
            steps = self._attention_steps(enc, seq, text_rows) if with_attention else []
        return {"text": text, "latency_ms": round(latency), "steps": steps,
                "device": str(self.device)}

    def _attention_steps(self, enc, seq, text_rows):
        special = {self.tok.bos_token_id, self.tok.eos_token_id, self.tok.pad_token_id}
        if seq and seq[0] != self.tok.bos_token_id:
            seq = [self.tok.bos_token_id] + seq
        ids = torch.tensor([seq], device=self.device)
        o = self.model.transformer_decoder(input_ids=ids, encoder_hidden_states=enc,
                                           output_attentions=True, return_dict=True)
        # mean over the reading heads -> (T_dec, T_enc)
        att = torch.stack([o.cross_attentions[l][0, h] for l, h in READING_HEADS]).mean(0).float().cpu().numpy()
        T_enc = att.shape[1]
        # encoder step i is centred at input row ~ 4*i + 8 (4x pooling + 4-wide conv)
        centres = (np.arange(T_enc) * 4 + 8) / max(1, text_rows)  # fraction of image width
        bins = np.linspace(0, 1, ATTN_BINS)
        steps, prev_text = [], ""
        for k in range(1, len(seq)):
            tok_id = seq[k]
            if tok_id in special:
                continue
            a = att[k - 1]  # attention used to *predict* token k
            valid = centres <= 1.02
            v = np.interp(bins, centres[valid], a[valid], left=0, right=0)
            v = cv2.GaussianBlur(v.reshape(1, -1).astype(np.float32), (1, 0), 3).ravel()
            v = v / (v.max() + 1e-9)
            prefix = self.tok.decode([t for t in seq[: k + 1] if t not in special]).strip()
            prefix = prefix.rstrip("�")
            if prefix == prev_text and steps:
                steps[-1]["attn"] = np.maximum(np.array(steps[-1]["attn"]), v).round(3).tolist()
                continue
            prev_text = prefix
            centroid = float((bins * v).sum() / (v.sum() + 1e-9))
            steps.append({"text": prefix, "attn": v.round(3).tolist(), "x": round(centroid, 4)})
        return steps


def read_gray(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode image")
    if img.ndim == 3 and img.shape[2] == 4:  # transparent PNG -> on white
        alpha = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

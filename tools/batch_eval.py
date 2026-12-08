"""Run the demo pipeline over the UHWR test set (model + Tesseract) to validate the
preprocessing and to choose preset images. On the 1,061 test lines it gives 8.98% standard CER
(6.48% with the training repo's space-joined metric).

usage: python tools/batch_eval.py /path/to/Datasets out.csv   (expects data_uhwr/test.csv under it)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import cv2
import pandas as pd
from tqdm import tqdm

import baseline
from cer import compare, normalize
from inference import Recognizer

root, out = Path(sys.argv[1]), sys.argv[2]
df = pd.read_csv(root / "data_uhwr" / "test.csv")
r = Recognizer()
print("device", r.device, "| tesseract", baseline.AVAILABLE)
rows, errs, chars = [], 0, 0
for _, row in tqdm(df.iterrows(), total=len(df)):
    g = cv2.imread(str(root / row.file_name), cv2.IMREAD_GRAYSCALE)
    o = r.recognize(g, with_attention=False)
    c = compare(row.text, o["text"])
    tess = baseline.run(g)
    ct = compare(row.text, tess)["cer"] if tess is not None else None
    errs += c["errors"]; chars += c["ref_len"]
    rows.append(dict(file_name=row.file_name, gt=normalize(row.text), pred=o["text"], cer=c["cer"],
                     tess=tess, tess_cer=ct, width=g.shape[1], height=g.shape[0]))
res = pd.DataFrame(rows)
res.to_csv(out, index=False, encoding="utf-8")
print(f"corpus CER (model): {errs / chars:.4f}   mean line CER: {res.cer.mean():.4f}")
if res.tess_cer.notna().any():
    print(f"mean line CER (tesseract): {res.tess_cer.mean():.4f}")
print(f"lines with CER 0: {(res.cer == 0).sum()} / {len(res)}")

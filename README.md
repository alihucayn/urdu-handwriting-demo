# Urdu Handwriting Recognition: live demo

A live web demo of a line-level Urdu handwriting recognition model. Pick a handwritten line or upload a photo, watch the model read it right to left, and compare its reading with ordinary OCR (Tesseract).

![The demo after reading a sample line](docs/screenshot.png)

- **Model:** CNN → RoBERTa-style Transformer encoder → GPT-2 decoder, trained on the UHWR dataset (`weights/best_model_uhwr_icdar.pt`, 79 MB, included).
- **Accuracy:** 8.98% character error rate on the 1,061-line UHWR test set (Tesseract: 64.8%). See [About the accuracy numbers](#about-the-accuracy-numbers).
- **Runs locally and offline:** Apple Silicon GPU (MPS), NVIDIA GPU or CPU, about 1 to 2 seconds per line on a laptop CPU.
- **No build step:** FastAPI backend, plain HTML/CSS/JS frontend.

## What's in the repo

| Path | Contents |
|---|---|
| `weights/` | the trained model (stored with Git LFS) |
| `presets/` | the 6 sample lines shown in the demo, with ground truth and cached results in `presets.json` |
| `samples/urdu_handwriting_samples/` | 10 more test lines to try through the upload button, with `ground_truth.csv` |
| `backend/` | `app.py` (API) · `inference.py` (model, preprocessing, attention) · `baseline.py` (Tesseract) · `cer.py` (scoring) · `model/` · `vocabs/ved/` (decoder vocabulary) |
| `frontend/` | `index.html` · `styles.css` · `app.js` · the bundled Noto Nastaliq Urdu font |
| `tools/` | developer scripts: full test-set evaluation, preset builder, UI screenshots |
| `run.sh`, `run.ps1` | one-command launchers for macOS/Linux and Windows |

## Installation

You need **Python 3.10, 3.11 or 3.12** (tested with 3.11) and **Git with [Git LFS](https://git-lfs.com)**, since the model file is stored with LFS.

### 1. Get the code and the model

```bash
git lfs install
git clone https://github.com/alihucayn/urdu-handwriting-demo.git
cd urdu-handwriting-demo
```

Check that the model downloaded: `weights/best_model_uhwr_icdar.pt` should be about 79 MB. If it is a tiny text file, run:

```bash
git lfs pull
```

### 2. Start it

The launchers create a virtual environment in `.venv` on the first run, install `requirements.txt` (a few minutes, mostly PyTorch), start the server and open http://localhost:8000.

**macOS or Linux**

```bash
./run.sh
```

**Windows (PowerShell)**

```powershell
.\run.ps1
```

If PowerShell blocks the script, run `powershell -ExecutionPolicy Bypass -File .\run.ps1`.

### Manual install

If you'd rather manage the environment yourself:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --app-dir backend --port 8000
```

Then open http://localhost:8000.

**Linux without an NVIDIA GPU:** to avoid downloading the large CUDA build of PyTorch, install the CPU build first, then the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Tesseract (optional)

Tesseract powers the "ordinary text-reading software" comparison.

- **Without it:** the 6 samples still show their Tesseract results, which are cached in `presets/presets.json`. Uploaded photos show the model's reading but no Tesseract comparison.
- **To install it with Urdu:**

| OS | Install |
|---|---|
| macOS | `brew install tesseract tesseract-lang` |
| Ubuntu/Debian | `sudo apt install tesseract-ocr tesseract-ocr-urd` |
| Windows | the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki); tick **Urdu** under additional languages |

The demo finds Tesseract on your `PATH` or in the usual install folders. The cached sample results used the more accurate `tessdata_best` Urdu model. To match them on uploads, download `urd.traineddata` from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) into a folder and point `TESSDATA_DIR` at it.

### Options

Set these as environment variables (for example `DEVICE=cpu ./run.sh`, or `$env:DEVICE="cpu"` in PowerShell):

| Variable | Default | Use |
|---|---|---|
| `DEVICE` | auto (`cuda`, then `mps`, then `cpu`) | force `cpu` if the Apple GPU (MPS) misbehaves |
| `PORT` | `8000` | port for `run.sh` (`run.ps1` takes `-Port`) |
| `TESSERACT_CMD` | found automatically | full path to the `tesseract` binary |
| `TESSDATA_DIR` | Tesseract's own | folder holding `urd.traineddata` (for example `tessdata_best`) |

## Using the demo

| Key | Action |
|---|---|
| 1–6 | run a sample |
| U | upload an image (you can also drag and drop, or paste with ⌘V / Ctrl+V) |
| Space | replay the reading animation |
| R | reset |
| F | fullscreen |
| ? | show or hide these shortcuts in the footer (hidden by default, so the audience doesn't see them) |

- **During the reading:** the teal glow on the image is the decoder's cross-attention, which is where the model is looking as it writes each piece of text.
- **Results:** three rows (what was written, the model, Tesseract), each with its reading and the share of letters read correctly. Mistakes are boxed in black.
- **Uploads:** the model reads one line at a time. The upload is cleaned up first (background flattened, denoised, cropped to the ink), and the page shows the cleaned image. Type the true text into the field that appears; the score, the comparison and the verdict then update as you type.
- **Wording:** the page is written for a non-technical audience. It shows accuracy (1 − CER) rather than CER, and calls Tesseract "ordinary text-reading software".

## Examples

- **Samples 1–6** (`presets/`) are hand-picked test lines: five read perfectly, and sample 2 has one missed letter (ملے read as لے), to show that mistakes are not hidden.
- **10 more lines** in `samples/urdu_handwriting_samples/` are test lines the model reads perfectly. Upload any of them and paste its text from `ground_truth.csv` into the truth field to score it.
- **Your own photo:** one line, dark pen on white paper, good light, the line filling most of the frame.

All 16 example images are from the UHWR test split, which the model never saw in training. The footer's numbers cover the whole test set, not just these hand-picked lines.

## Presenting it: a 2-minute script

Run the launcher once before the day, so that the first-run install is done. Press **F** for fullscreen.

| Time | Do | Say |
|---|---|---|
| 0:00 | Idle screen | "Urdu is written in Nastaliq: cursive, right to left, and letters change shape and stack diagonally. Off-the-shelf OCR breaks on it, and on handwriting even more." |
| 0:15 | Press **1** | "Watch the glow: that is where the AI is looking. It reads right to left, as you would, and writes as it goes." |
| 0:30 | Results appear | "Every letter right. Ordinary text-reading software on the same line gets only about a third of the letters right." |
| 0:45 | Press **2** | "Here it misses one letter (ملے → لے), boxed in black. We don't hide mistakes." |
| 1:05 | Press **U** and drop a phone photo | "Now an image it has never seen, taken just now on a phone." (Type the truth to score it.) |
| 1:45 | Point at the footer | "On 1,061 handwritten lines it had never seen, it read 91% of letters correctly, against 35% for ordinary software, running live on this laptop." |

## About the accuracy numbers

- **Scoring:** per-line and headline figures are standard character error rates with spaces removed, since word spacing in handwritten Urdu is ambiguous (`backend/cer.py`). The page shows accuracy = 1 − CER.
- **Full test set:** `tools/batch_eval.py` over all 1,061 lines of the UHWR test split gives **8.98%** CER for the model and 64.8% for Tesseract (`tessdata_best`, `--psm 7`).
- **Why the training code reports 6.48%:** its `compute_cer` joins characters with spaces (`" ".join(p)`) before calling the Hugging Face `cer` metric, which counts the inserted spaces as correct characters. The model's outputs are identical either way.

## How it works

- **Preprocessing:** grayscale, scaled to fit a 1600 × 64 canvas with the aspect ratio kept, inverted, exactly as in training.
- **Decoding:** beam search with 5 beams, length penalty 0.6, up to 256 tokens.
- **The reading animation:** after decoding, one teacher-forced decoder pass records cross-attention. Three heads in the last decoder layer (`READING_HEADS` in `backend/inference.py`) move steadily right to left as tokens are generated (Spearman ≈ −0.95 on test lines). Their average, per token, is drawn as the glow.

## Troubleshooting

| Problem | Fix |
|---|---|
| `weights/best_model_uhwr_icdar.pt` is tiny, or loading fails with an unpickling error | the LFS file wasn't fetched: `git lfs pull` |
| Errors on an Apple Silicon Mac | `DEVICE=cpu ./run.sh` |
| No Tesseract comparison on uploads | install Tesseract with the Urdu language (see above) and restart |
| Port 8000 already in use | `PORT=8080 ./run.sh`, or `.\run.ps1 -Port 8080` |
| Reading is poor on your photo | one line only, dark ink, plain background, line filling the frame |

## Developer tools

```bash
pip install -r requirements-dev.txt
python tools/batch_eval.py /path/to/Datasets out.csv          # model + Tesseract over data_uhwr/test.csv
python tools/build_presets.py /path/to/Datasets <images...>   # rebuild presets/presets.json
python tools/ui_check.py http://localhost:8000 shots/         # screenshots of each UI state (needs `playwright install chromium`)
```

The two dataset scripts expect the UHWR dataset laid out as `data_uhwr/test.csv` and `data_uhwr/Dataset/images/` under the folder you pass.

## Credits and licensing

- **Model code** in `backend/model/` and the decoder vocabulary in `backend/vocabs/ved/` are copied from the ICPR training repository.
- **Example images** come from the UHWR dataset test split. Check the dataset's terms before redistributing them publicly.
- **Font:** Noto Nastaliq Urdu, under the SIL Open Font License 1.1.
- **License:** no license has been chosen for this repository yet.

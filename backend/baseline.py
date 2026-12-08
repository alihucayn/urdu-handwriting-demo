"""Generic OCR baseline: Tesseract with its Urdu model, run on the same line image.

Lookup order for the binary: $TESSERACT_CMD, then PATH, then the usual Homebrew, Linux and Windows install paths.
$TESSDATA_DIR can point to a folder holding urd.traineddata (e.g. tessdata_best)."""
import os
import shutil

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None

_cmd = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
for cand in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract",
             "C:/Program Files/Tesseract-OCR/tesseract.exe"):
    if not _cmd and os.path.exists(cand):
        _cmd = cand
if pytesseract and _cmd:
    pytesseract.pytesseract.tesseract_cmd = _cmd

_config = "--psm 7"
if os.environ.get("TESSDATA_DIR"):  # folder holding urd.traineddata (e.g. tessdata_best)
    os.environ["TESSDATA_PREFIX"] = os.environ["TESSDATA_DIR"]


def available() -> bool:
    if not (pytesseract and _cmd):
        return False
    try:
        return "urd" in pytesseract.get_languages(config=_config)
    except Exception:
        return False


AVAILABLE = available()


def run(gray: np.ndarray):
    """Returns the Tesseract transcription, or None if Tesseract isn't installed."""
    if not AVAILABLE:
        return None
    img = gray
    if img.shape[0] < 100:  # give Tesseract a fair x-height
        s = 100 / img.shape[0]
        img = cv2.resize(img, (int(img.shape[1] * s), 100), interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    try:
        txt = pytesseract.image_to_string(img, lang="urd", config=_config)
    except Exception:
        return None
    return " ".join(txt.split())

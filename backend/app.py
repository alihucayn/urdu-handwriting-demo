"""FastAPI server for the Urdu handwriting recognition demo.

Run from demo/:  uvicorn app:app --app-dir backend --port 8000
"""
import json
import logging
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import baseline
from cer import compare
from inference import Recognizer, clean_upload, read_gray, to_png_b64

DEMO = Path(__file__).resolve().parents[1]
PRESET_DIR = DEMO / "presets"
FRONTEND = DEMO / "frontend"
log = logging.getLogger("demo")

state = {}
# Standard character error rate (spaces removed) of best_model_uhwr_icdar.pt on all 1,061
# lines of data_uhwr/test.csv, measured with tools/batch_eval.py. (The repo's compute_cer
# joins characters with spaces before scoring, which reports 6.48% for the same outputs.)
TEST_CER = 0.0898


def load_presets():
    p = PRESET_DIR / "presets.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@asynccontextmanager
async def lifespan(_app):
    state["rec"] = Recognizer()
    state["presets"] = {p["id"]: p for p in load_presets()}
    # warm-up so the first click on stage is fast
    first = next(iter(state["presets"].values()), None)
    if first:
        state["rec"].recognize(cv2.imread(str(PRESET_DIR / first["file"]), cv2.IMREAD_GRAYSCALE))
    log.warning("model ready on %s | tesseract: %s", state["rec"].device, baseline.AVAILABLE)
    yield


app = FastAPI(lifespan=lifespan)


def package(result, gt, tess_text, image):
    out = dict(result)
    out["image"] = image
    out["gt"] = gt
    out["compare"] = compare(gt, result["text"]) if gt else None
    out["baseline"] = {
        "available": tess_text is not None,
        "text": tess_text,
        "compare": compare(gt, tess_text) if (gt and tess_text is not None) else None,
    }
    return out


@app.get("/api/info")
def info():
    rec = state["rec"]
    return {"device": str(rec.device), "tesseract": baseline.AVAILABLE,
            "test_cer": TEST_CER, "test_lines": 1061}


@app.get("/api/presets")
def presets():
    return [{"id": p["id"], "file": f"/presets/{p['file']}", "gt": p["gt"], "label": p.get("label", "")}
            for p in state["presets"].values()]


@app.post("/api/recognize/preset/{pid}")
def recognize_preset(pid: str):
    p = state["presets"].get(pid)
    if not p:
        raise HTTPException(404, "unknown preset")
    gray = cv2.imread(str(PRESET_DIR / p["file"]), cv2.IMREAD_GRAYSCALE)
    image = f"/presets/{p['file']}"
    try:
        res = state["rec"].recognize(gray)
        res["cached"] = False
    except Exception:  # never die on stage: fall back to the cached run
        traceback.print_exc()
        res = dict(p["cached"], cached=True)
    # presets use the Tesseract output cached at build time (tessdata_best Urdu model,
    # the strongest Tesseract setting) so results on stage are identical on every machine
    tess = p.get("tesseract")
    if tess is None:
        tess = baseline.run(gray)
    return package(res, p["gt"], tess, image)


@app.post("/api/recognize")
async def recognize_upload(file: UploadFile = File(...), gt: str = Form("")):
    data = await file.read()
    try:
        gray = clean_upload(read_gray(data))
    except ValueError as e:
        raise HTTPException(400, str(e))
    res = state["rec"].recognize(gray)
    res["cached"] = False
    return package(res, gt.strip(), baseline.run(gray), to_png_b64(gray))


class CompareIn(BaseModel):
    ref: str
    hyp: str
    tess: str | None = None


@app.post("/api/compare")
def compare_api(body: CompareIn):
    return {"compare": compare(body.ref, body.hyp) if body.ref.strip() else None,
            "baseline": compare(body.ref, body.tess) if (body.ref.strip() and body.tess is not None) else None}


app.mount("/presets", StaticFiles(directory=PRESET_DIR), name="presets")
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
# extra test lines (with ground_truth.csv) to try through the upload card
if (DEMO / "samples").is_dir():
    app.mount("/samples", StaticFiles(directory=DEMO / "samples"), name="samples")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")

"""Copy the chosen test lines into demo/presets and cache a full run for each
(prediction, attention steps, Tesseract output) in presets.json.

usage: python tools/build_presets.py /path/to/Datasets data_uhwr/Dataset/images/03746.jpg ...
"""
import json
import shutil
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO / "backend"))

import cv2
import pandas as pd

import baseline
from cer import normalize
from inference import Recognizer

root = Path(sys.argv[1])
files = sys.argv[2:]
gt = pd.read_csv(root / "data_uhwr" / "test.csv").set_index("file_name")["text"]
out_dir = DEMO / "presets"
out_dir.mkdir(exist_ok=True)
r = Recognizer()
presets = []
for i, f in enumerate(files, 1):
    name = Path(f).name
    shutil.copy(root / f, out_dir / name)
    g = cv2.imread(str(out_dir / name), cv2.IMREAD_GRAYSCALE)
    res = r.recognize(g)
    presets.append({
        "id": Path(f).stem, "file": name, "gt": normalize(gt[f]), "label": f"Sample {i}",
        "source": f, "cached": res, "tesseract": baseline.run(g),
    })
    print(name, "|", res["text"])
(out_dir / "presets.json").write_text(json.dumps(presets, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", len(presets), "presets")

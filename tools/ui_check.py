"""Screenshot the demo UI through its states (needs `pip install playwright`).
usage: python tools/ui_check.py http://localhost:8765 OUT_DIR [upload_image]"""
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

url, out = sys.argv[1], Path(sys.argv[2])
upload = sys.argv[3] if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": int(os.environ.get("VH", "900"))}, device_scale_factor=1)
    pg.on("console", lambda m: m.type in ("error", "warning") and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(url)
    pg.wait_for_selector(".card[data-id]")
    pg.wait_for_timeout(800)
    pg.screenshot(path=out / "1_idle.png")
    pg.keyboard.press("1")
    pg.wait_for_timeout(1500)
    pg.screenshot(path=out / "2_sweep_early.png")
    pg.wait_for_timeout(900)
    pg.screenshot(path=out / "3_sweep_mid.png")
    pg.wait_for_timeout(4500)
    pg.screenshot(path=out / "4_results.png")
    pg.keyboard.press("2")
    pg.wait_for_timeout(7500)
    pg.screenshot(path=out / "5_results_errors.png")
    if upload:
        pg.set_input_files("#file", upload)
        pg.wait_for_timeout(8000)
        pg.screenshot(path=out / "6_upload.png")
        pg.fill("#gt-input", "توجہ نہیں دی گئی جن کی وجہ سے یہ زہریلی اور")
        pg.wait_for_timeout(2500)
        pg.screenshot(path=out / "7_upload_scored.png")
    b.close()
print("console errors:", errors or "none")

"""Render stage.html with Playwright. Usage: capture.py stills <outdir> | video <fps> <dur> [mode] | frames <outdir> <mode> t1 t2 ...
video mode streams length-prefixed PNG frames to stdout (one frame in memory at a time)."""
import json, os, struct, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
HERE = Path(__file__).parent
html = (HERE / "stage.html").read_text().replace("__PAYLOAD__", (HERE / "payload.json").read_text())
page_path = HERE / "_stage_render.html"   # next to fonts/ so relative font URLs resolve; removed at exit
page_path.write_text(html)
STILLS = ["hero_final", "oneway_final", "maps_final"]
try:
    with sync_playwright() as p:
        b = p.chromium.launch()
        def page(mode):
            pg = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            pg.goto("file://" + str(page_path))
            fams = pg.evaluate(f"setup({json.dumps(mode)})")
            if errs: raise SystemExit(f"page errors: {errs}")
            print("fonts loaded:", fams, file=sys.stderr)
            return pg
        mode = sys.argv[1]
        if mode == "stills":
            out = Path(sys.argv[2])
            for s in STILLS:
                pg = page(s); pg.locator("#stage").screenshot(path=str(out / f"{s}.png")); pg.close()
        elif mode == "frames":   # frames <outdir> <videomode> t1 t2 ...
            out = Path(sys.argv[2]); vm = sys.argv[3]; pg = page(vm); tag = vm.replace("video:", "").replace("video", "post1")
            for t in map(float, sys.argv[4:]):
                pg.evaluate(f"render({t})"); pg.locator("#stage").screenshot(path=str(out / f"{tag}_{t:05.2f}.png"))
        elif mode == "video":
            fps, dur = int(sys.argv[2]), float(sys.argv[3]); pg = page(sys.argv[4] if len(sys.argv) > 4 else "video")
            o = sys.stdout.buffer
            for i in range(int(round(fps * dur))):
                pg.evaluate(f"render({i / fps})")
                png = pg.screenshot(clip={"x": 0, "y": 0, "width": 1600, "height": 900})
                o.write(struct.pack(">I", len(png))); o.write(png); o.flush()
        b.close()
finally:
    page_path.unlink(missing_ok=True)

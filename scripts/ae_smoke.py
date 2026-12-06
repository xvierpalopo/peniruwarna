#!/usr/bin/env python3
"""Live smoke test against a running AE 2025 (dev only; needs a comp with the footage layer selected).

  .venv/bin/python scripts/ae_smoke.py [reference_image] [--log slog3 --gamut sgamut3cine]

1. getContext -> selected footage layer     4. createGrade (5 [PW] layers, LUTs via .ffx)
2. exportFrame (poll async PNG)             5. render graded frame in AE, compare with engine preview
3. engine `match` (CLI, JSON contract)      6. restoreOriginal, createGrade again, groupGrade
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import ae_run  # noqa: E402

ROOT = ae_run.ROOT
OUT = os.path.join(ROOT, ".tmp", "smoke")
PY = os.path.join(ROOT, ".venv", "bin", "python")


def wait_file(path, timeout=30):
    last = -1
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(path):
            size = os.path.getsize(path)
            if size > 0 and size == last:
                return path
            last = size
        time.sleep(0.25)
    raise TimeoutError(path)


def ok(res):
    if not res["ok"]:
        raise SystemExit("JSX error: %s" % res["error"])
    return res["data"]


def main(argv):
    ref = argv[0] if argv and not argv[0].startswith("--") else os.path.join(ROOT, "Film Color Palette", "images.jpeg")
    log = argv[argv.index("--log") + 1] if "--log" in argv else "rec709"
    gamut = argv[argv.index("--gamut") + 1] if "--gamut" in argv else "rec709"
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    report = {}

    ctx = ok(ae_run.dispatch("getContext"))
    if not ctx["layer"]:
        raise SystemExit("select the footage layer in an open comp first")
    layer = ctx["layer"]["ref"]
    report["layer"] = layer

    frame = os.path.join(OUT, "frame.png")
    t0 = time.time()
    ok(ae_run.dispatch("exportFrame", {"layer": layer, "outPath": frame}))
    wait_file(frame)
    report["exportFrameSec"] = round(time.time() - t0, 2)

    req = {"source": {"framePath": frame, "colorSpace": {"log": log, "gamut": gamut}},
           "reference": {"path": ref, "kind": "auto"},
           "options": {"strength": 0.7, "separateSkin": True, "protectSkin": True},
           "output": {"dir": OUT, "name": "smoke", "previewPath": os.path.join(OUT, "engine_preview.png")}}
    p = subprocess.run([PY, "-m", "peniruwarna_engine", "match"], cwd=os.path.join(ROOT, "engine"),
                       input=json.dumps(req), capture_output=True, text=True)
    env = json.loads(p.stdout)
    if not env["ok"]:
        raise SystemExit("engine error: %s" % env["error"])
    recipe = env["data"]
    report["engineMs"] = env["timingMs"]
    report["warnings"] = env["warnings"]

    g = ok(ae_run.dispatch("createGrade", {"layer": layer, "recipe": recipe}))
    report["created"] = g["created"]
    report["lutAttach"] = g["lutAttach"]

    rendered = os.path.join(OUT, "ae_graded.png")
    ae_run.run_jsx("var c = app.project.itemByID(%d); try { c.saveFrameToPng(c.time, new File(%s)); } catch (e) {} return 1;"
                   % (layer["compId"], json.dumps(rendered)))
    wait_file(rendered)

    import cv2
    import numpy as np
    ae = cv2.imread(rendered).astype(np.float64) / 255
    pv = cv2.imread(req["output"]["previewPath"]).astype(np.float64) / 255
    ae = cv2.resize(ae, (pv.shape[1], pv.shape[0]), interpolation=cv2.INTER_AREA)
    src = cv2.resize(cv2.imread(frame).astype(np.float64) / 255, (pv.shape[1], pv.shape[0]), interpolation=cv2.INTER_AREA)
    report["meanAbsDiff_AE_vs_engine"] = round(float(np.abs(ae - pv).mean()), 4)
    report["meanAbsChange_vs_source"] = round(float(np.abs(ae - src).mean()), 4)

    ctx2 = ok(ae_run.dispatch("getContext"))
    report["pwLayersAfterGrade"] = ctx2["pwLayers"]
    report["restore"] = ok(ae_run.dispatch("restoreOriginal", {"compId": layer["compId"]}))
    report["pwLayersAfterRestore"] = ok(ae_run.dispatch("getContext"))["pwLayers"]
    ok(ae_run.dispatch("createGrade", {"layer": layer, "recipe": recipe}))
    report["group"] = ok(ae_run.dispatch("groupGrade", {"layer": layer}))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])

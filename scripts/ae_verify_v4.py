#!/usr/bin/env python3
"""Live After Effects 2025 verification for peniruwarna v4 (5 real clips + explicit TV-range parity check).

Usage:
  .venv/bin/python scripts/ae_verify_v4.py

Safety:
- Creates temporary comps + temporary imported footage in the open AE project, then ALWAYS removes
  all temporary items in a finally block so any user project remains untouched.
- Read-only footage folders are never modified.
- Reports explicit TV-range level consistency (AE exportFrame vs ffmpeg decode) for both new Log videos.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "engine"))

import ae_run  # noqa: E402
import ae_verify_v3 as v3_ae  # noqa: E402
from peniruwarna_engine import colorspace as cs, skin  # noqa: E402

OUT = os.path.join(ROOT, ".tmp", "ae_verify_v4")


def check_tv_range_parity(ae_frame_png: str, media_path: str, seek_sec: float, case_dir: str) -> dict:
    """Compare raw AE exportFrame PNG vs ffmpeg decoded frame at the same timestamp."""
    ff_png = os.path.join(case_dir, "ffmpeg_raw.png")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(seek_sec), "-i", media_path, "-frames:v", "1", ff_png],
        check=True,
    )
    ae = cv2.imread(ae_frame_png)[..., ::-1].astype(np.float64) / 255.0
    ff = cv2.imread(ff_png)[..., ::-1].astype(np.float64) / 255.0
    if ae.shape[:2] != ff.shape[:2]:
        ff = cv2.resize(ff.astype(np.float32), (ae.shape[1], ae.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float64)
    pcts = [0.1, 1, 5, 50, 95, 99, 99.9]
    ae_p = [round(float(x), 4) for x in np.percentile(ae, pcts)]
    ff_p = [round(float(x), 4) for x in np.percentile(ff, pcts)]
    diff = np.abs(ae - ff)
    return {
        "percentiles": pcts,
        "ae_levels": ae_p,
        "ffmpeg_levels": ff_p,
        "black_p01_diff": round(abs(ae_p[0] - ff_p[0]), 4),
        "mid_p50_diff": round(abs(ae_p[3] - ff_p[3]), 4),
        "white_p999_diff": round(abs(ae_p[6] - ff_p[6]), 4),
        "mean_abs_rgb_diff": round(float(diff.mean()), 5),
        "max_abs_rgb_diff": round(float(diff.max()), 4),
    }


def verify_scenario(name: str, media_path: str, seek_sec: float, ref_path: str,
                    log="rec709", gamut="rec709", check_controls=False,
                    check_clip4_metrics=False, check_tv_range=False):
    print(f"\n--- Live AE v4 Scenario: {name} ---")
    case_dir = os.path.join(OUT, name)
    os.makedirs(case_dir, exist_ok=True)
    existing_ids = v3_ae.list_project_ids()
    report = {"scenario": name, "media": os.path.basename(media_path), "log": log, "gamut": gamut}

    try:
        info = v3_ae.import_temp_comp(media_path, seek_sec, f"[PW_V4] {name}", timeout=75)
        ctx = v3_ae.ok(ae_run.dispatch("getContext", {}, timeout=60), "getContext")
        layer_ref = ctx["layer"]["ref"]

        frame_png = os.path.join(case_dir, "frame.png")
        t0 = time.time()
        v3_ae.ok(ae_run.dispatch("exportFrame", {"layer": layer_ref, "outPath": frame_png}, timeout=75), "exportFrame")
        v3_ae.wait_file(frame_png, timeout=45)
        report["exportFrameSec"] = round(time.time() - t0, 2)

        if check_tv_range:
            report["tvRangeParity_AE_vs_ffmpeg"] = check_tv_range_parity(frame_png, media_path, seek_sec, case_dir)

        recipe, eng_ms, warns, pv_png = v3_ae.run_engine_match(
            frame_png, ref_path, log, gamut, case_dir, name, strength=0.7
        )
        report["engineMs"] = round(eng_ms, 1)
        report["warnings"] = [w["code"] for w in warns]
        report["facesDetected"] = len(recipe["source"]["faces"])

        g = v3_ae.ok(ae_run.dispatch("createGrade", {"layer": layer_ref, "recipe": recipe}, timeout=90), "createGrade")
        report["createdLayers"] = len(g["created"])
        report["lutAttach"] = g["lutAttach"]
        assert len(g["created"]) == 5, f"Expected 5 [PW] layers, got {len(g['created'])}"
        assert g["lutAttach"]["filmMatch"] == "preset", f"LUT not attached via preset: {g['lutAttach']}"
        if log != "rec709":
            assert g["lutAttach"]["cstIn"] == "preset", f"CST LUT not attached via preset: {g['lutAttach']}"

        ae_png = os.path.join(case_dir, "ae_render.png")
        v3_ae.render_comp_png(info["compId"], ae_png, timeout=75)
        mean_diff, max_diff, ae_rgb = v3_ae.compare_images(ae_png, pv_png)
        report["meanAbsDiff_AE_vs_engine"] = round(mean_diff, 5)
        report["maxAbsDiff_AE_vs_engine"] = round(max_diff, 4)
        assert mean_diff < 0.01, f"{name}: AE vs engine mean diff {mean_diff:.5f} >= 0.01"

        if check_clip4_metrics:
            src_raw = cv2.imread(frame_png)[..., ::-1].astype(np.float64) / 255.0
            src_rs = cv2.resize(src_raw.astype(np.float32), (ae_rgb.shape[1], ae_rgb.shape[0]),
                                interpolation=cv2.INTER_AREA).astype(np.float64)
            faces = skin.detect_faces(src_rs)
            sm = skin.build_model(src_rs, faces)
            mask = skin.skin_mask(src_rs, sm).reshape(-1)
            li = cs.display709_to_oklab(src_rs.reshape(-1, 3))
            lo = cs.display709_to_oklab(ae_rgb.reshape(-1, 3))
            ha = float(np.degrees(np.arctan2(li[mask, 2].mean(), li[mask, 1].mean())))
            hb = float(np.degrees(np.arctan2(lo[mask, 2].mean(), lo[mask, 1].mean())))
            hi_sk = li[mask, 0] > 0.70
            hi_c_in = float(np.hypot(li[mask][hi_sk, 1], li[mask][hi_sk, 2]).mean())
            hi_c_out = float(np.hypot(lo[mask][hi_sk, 1], lo[mask][hi_sk, 2]).mean())
            hi_c_ratio = hi_c_out / max(hi_c_in, 1e-6)
            report["ae_skin_hue_in_deg"] = round(ha, 2)
            report["ae_skin_hue_out_deg"] = round(hb, 2)
            report["ae_skin_hi_chroma_ratio"] = round(hi_c_ratio, 3)
            assert 33.0 <= hb <= 58.0, f"clip4 AE skin hue {ha:.1f}->{hb:.1f} deg not in healthy corridor"
            assert hi_c_ratio >= 0.70, f"clip4 AE forehead highlight chroma crushed ({hi_c_ratio:.3f})"

        if check_controls:
            s_res = v3_ae.ok(ae_run.dispatch("setStrength", {"compId": info["compId"], "opacity": 40.0}, timeout=60), "setStrength")
            t_res = v3_ae.ok(ae_run.dispatch("setTexture", {"compId": info["compId"], "enabled": True}, timeout=60), "setTexture")
            ctx_mid = v3_ae.ok(ae_run.dispatch("getContext", {}, timeout=60), "getContext_mid")
            assert abs(ctx_mid["grade"]["strength"] - 0.4) < 0.01, ctx_mid["grade"]
            assert ctx_mid["grade"]["textureEnabled"] is True, ctx_mid["grade"]
            report["controlsOk"] = True

        r_res = v3_ae.ok(ae_run.dispatch("restoreOriginal", {"compId": info["compId"]}, timeout=60), "restoreOriginal")
        ctx_end = v3_ae.ok(ae_run.dispatch("getContext", {}, timeout=60), "getContext_end")
        report["restoredRemoved"] = len(r_res.get("removed", []))
        report["pwLayersAfterRestore"] = len(ctx_end.get("pwLayers", []))
        assert report["pwLayersAfterRestore"] == 0, f"Leftover [PW] layers after restore: {ctx_end['pwLayers']}"
        report["ok"] = True
        print(json.dumps(report, indent=2))
        return report
    finally:
        v3_ae.cleanup_new_items(existing_ids)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT, exist_ok=True)

    ping = v3_ae.ok(ae_run.dispatch("ping", {}, timeout=30), "ping")
    print(f"AE connected: {ping}")
    ids_before = v3_ae.list_project_ids()

    results = []
    try:
        results.append(verify_scenario(
            "clip4_rec709",
            os.path.join(ROOT, "Clip Film", "4.mp4"), 3.0,
            os.path.join(ROOT, "Film Color Palette", "images (2).jpeg"),
            log="rec709", gamut="rec709", check_clip4_metrics=True,
        ))
        results.append(verify_scenario(
            "clip1_rec709",
            os.path.join(ROOT, "Clip Film", "1.mp4"), 3.0,
            os.path.join(ROOT, "Film Color Palette", "images.jpeg"),
            log="rec709", gamut="rec709", check_controls=True,
        ))
        results.append(verify_scenario(
            "real_slog3_forest",
            os.path.join(ROOT, "REAL SLOG", "Sony A7S III movie XAVC HS PP 8 0EV.MP4"), 2.0,
            os.path.join(ROOT, "Film Color Palette", "images (2).jpeg"),
            log="slog3", gamut="sgamut3cine",
        ))
        results.append(verify_scenario(
            "real_slog3_waterfall",
            os.path.join(ROOT, "REAL SLOG", "9960514-hd_1920_1080_30fps.mp4"), 15.0,
            os.path.join(ROOT, "Film Color Palette", "images (2).jpeg"),
            log="slog3", gamut="sgamut3cine", check_tv_range=True,
        ))
        results.append(verify_scenario(
            "real_arri_logc3",
            os.path.join(ROOT, "REAL SLOG", "Skin Colour.mov"), 4.4,
            os.path.join(ROOT, "Film Color Palette", "images (2).jpeg"),
            log="arri_logc3", gamut="awg3", check_tv_range=True,
        ))
    finally:
        ids_after = v3_ae.list_project_ids()
        leftover_new = sorted(ids_after - ids_before)
        if os.path.isdir(OUT):
            shutil.rmtree(OUT)

    summary = {
        "aeVersion": ping["aeVersion"],
        "projectItemsBefore": len(ids_before),
        "projectItemsAfter": len(ids_after),
        "leftoverNewIds": leftover_new,
        "allPassed": all(r.get("ok") for r in results) and len(leftover_new) == 0,
        "scenarios": results,
    }
    report_path = os.path.join(ROOT, ".audit", "v4_ae_verify.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== AE LIVE V4 VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if not summary["allPassed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

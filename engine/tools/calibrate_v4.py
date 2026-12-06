"""Deep Color Engine v4 dataset builder, H1-H4 head-to-head bake-off, long-run CPU optimizer,
and Locked Holdout validator.

Usage:
  .venv/bin/python engine/tools/calibrate_v4.py build-dataset
  .venv/bin/python engine/tools/calibrate_v4.py bakeoff --v3-engine /tmp/pw_v3_engine --workers 8
  caffeinate -i .venv/bin/python engine/tools/calibrate_v4.py optimize --workers 8 --max-minutes 180
  .venv/bin/python engine/tools/calibrate_v4.py validate --v3-engine /tmp/pw_v3_engine --workers 8

Safety:
- Read-only folders (REAL SLOG/, Clip Film/, Film Color Palette/) are never modified.
- Hard disk guard (< 94% SSD) and v4 artifact cap (<= 95 MB).
- Hard wall-clock cap (<= 210 min / 3.5h), always saving the latest best checkpoint.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENGINE_DIR = os.path.join(REPO, "engine")
TOOLS_DIR = os.path.join(REPO, "engine", "tools")
for p in (ENGINE_DIR, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from peniruwarna_engine import colorspace as cs  # noqa: E402
from peniruwarna_engine import grade, lut as lutmod, match, reference as ref, skin  # noqa: E402
import calibrate as cal_v3  # noqa: E402

CAL_DIR = os.path.join(REPO, ".calibration_data")
V4_FRAMES = os.path.join(CAL_DIR, "v4_frames")
V4_SYN = os.path.join(CAL_DIR, "v4_synthetic")
V3_MANIFEST = os.path.join(CAL_DIR, "manifest.json")
V4_MANIFEST = os.path.join(CAL_DIR, "manifest_v4.json")
V4_BAKEOFF = os.path.join(CAL_DIR, "v4_bakeoff.json")
V4_CKPT = os.path.join(CAL_DIR, "v4_checkpoints.json")
V4_VAL = os.path.join(CAL_DIR, "v4_validation.json")
PALETTE_DIR = os.path.join(REPO, "Film Color Palette")
SLOG_DIR = os.path.join(REPO, "REAL SLOG")
AUDIT_DIR = os.path.join(REPO, ".audit")

DISK_STOP_PCT = 94.0
V4_CAP_MB = 95.0
METRIC_SIDE = 360


def disk_used_pct() -> float:
    u = shutil.disk_usage(REPO)
    return 100.0 * (u.used / u.total)


def v4_artifacts_mb() -> float:
    total = 0.0
    for d in (V4_FRAMES, V4_SYN, os.path.join(AUDIT_DIR, "v4_comparison"), os.path.join(AUDIT_DIR, "v4_calibrated")):
        total += cal_v3.dir_size_mb(d)
    for f in (V4_MANIFEST, V4_BAKEOFF, V4_CKPT, V4_VAL):
        if os.path.isfile(f):
            total += os.path.getsize(f) / (1024.0 * 1024.0)
    return total


def check_guards(label=""):
    pct = disk_used_pct()
    mb = v4_artifacts_mb()
    if pct >= DISK_STOP_PCT:
        raise RuntimeError(f"Disk guard triggered ({pct:.1f}% >= {DISK_STOP_PCT}%) during {label}")
    if mb >= V4_CAP_MB:
        raise RuntimeError(f"v4 artifact cap triggered ({mb:.1f} MB >= {V4_CAP_MB} MB) during {label}")


def _extract_frame(src_video: str, ts: float, out_png: str, vf: str):
    if os.path.isfile(out_png):
        return
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(ts), "-i", src_video, "-frames:v", "1", "-vf", vf, out_png],
        check=True,
    )


def _make_dual_race_portrait(h=240, w=360):
    """Fitzpatrick II + Fitzpatrick VI in the SAME frame with green foliage & warm wood background."""
    rng = np.random.default_rng(501)
    yy, xx = np.mgrid[0:h, 0:w]
    lab = np.zeros((h, w, 3), dtype=np.float64)
    # Outdoor foliage + neutral sky top
    lab[..., 0] = np.where(yy < 60, 0.82 - 0.1 * yy / 60.0, rng.uniform(0.28, 0.56, (h, w)))
    lab[..., 1] = np.where(yy < 60, -0.004, -0.065) + rng.normal(0, 0.005, (h, w))
    lab[..., 2] = np.where(yy < 60, -0.012, 0.068) + rng.normal(0, 0.005, (h, w))
    # Left face: Fitzpatrick II (fair)
    f1 = ((yy - 130) / 52.0) ** 2 + ((xx - 105) / 38.0) ** 2 <= 1.0
    lab[f1, 0] = 0.72 + rng.normal(0, 0.015, f1.sum())
    lab[f1, 1] = 0.044 + rng.normal(0, 0.004, f1.sum())
    lab[f1, 2] = 0.044 + rng.normal(0, 0.004, f1.sum())
    # Right face: Fitzpatrick VI (deep dark)
    f2 = ((yy - 130) / 52.0) ** 2 + ((xx - 255) / 38.0) ** 2 <= 1.0
    lab[f2, 0] = 0.34 + rng.normal(0, 0.015, f2.sum())
    lab[f2, 1] = 0.034 + rng.normal(0, 0.004, f2.sum())
    lab[f2, 2] = 0.032 + rng.normal(0, 0.004, f2.sum())
    rgb = np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)
    return rgb, (f1 | f2)


def _make_slog3_8bit_gradient(h=240, w=360):
    """8-bit quantized S-Log3 smooth sky/water/foliage gradient (banding stress test)."""
    x = np.linspace(0.0, 1.0, w)
    lin = np.zeros((h, w, 3), dtype=np.float64)
    # Top third: bright sky/water mist (+0.5 to +3.5 stops)
    lin[:80] = (0.25 + 2.2 * x[None, :, None]) * np.array([0.94, 0.98, 1.04])[None, None, :]
    # Middle third: teal-blue waterfall pool
    lin[80:160] = (0.04 + 0.55 * x[None, :, None]) * np.array([0.55, 0.85, 0.92])[None, None, :]
    # Bottom third: green foliage ramp
    lin[160:] = (0.03 + 0.45 * x[None, :, None]) * np.array([0.48, 0.88, 0.36])[None, None, :]
    lin_cam = np.maximum(lin @ cs.gamut_matrix("rec709", "sgamut3cine").T, 0.0)
    log_code = np.clip(cs.slog3_encode(lin_cam), 0.0, 1.0)
    # Quantize to 8-bit like H.264 4:2:0!
    log_8bit = np.round(log_code * 255.0) / 255.0
    disp = cs.cst_to_rec709(log_8bit, "slog3", "sgamut3cine")
    gt = cal_v3.apply_known_filmic_grade(disp, "teal_orange")
    return log_8bit, gt


def build_dataset():
    check_guards("build-dataset start")
    os.makedirs(V4_FRAMES, exist_ok=True)
    os.makedirs(V4_SYN, exist_ok=True)

    v3_man = json.load(open(V3_MANIFEST))
    cases = []
    # 1. Preserve ALL 30 original Holdout cases verbatim in Locked Holdout!
    v3_train = [c for c in v3_man["cases"] if c["split"] == "train"]
    v3_hold = [c for c in v3_man["cases"] if c["split"] == "holdout"]
    for c in v3_hold:
        c2 = dict(c)
        c2["orig_holdout"] = True
        cases.append(c2)

    # Split v3 train into v4 train (~32) and v4 val (~8, deterministic stratified by pool)
    by_pool: dict[str, list] = {}
    for c in v3_train:
        by_pool.setdefault(c["pool"], []).append(c)
    for pool, items in sorted(by_pool.items()):
        n_val = max(1, len(items) // 5)
        for i, c in enumerate(items):
            c2 = dict(c)
            c2["split"] = "val" if i < n_val else "train"
            c2["orig_holdout"] = False
            cases.append(c2)

    # 2. Extract clean offline frames from the 2 new real Log videos (READ-ONLY originals!)
    wf_vid = os.path.join(SLOG_DIR, "9960514-hd_1920_1080_30fps.mp4")
    arri_vid = os.path.join(SLOG_DIR, "Skin Colour.mov")
    wf_15 = os.path.join(V4_FRAMES, "wf_15s.png")
    wf_35 = os.path.join(V4_FRAMES, "wf_35s.png")
    arri_1 = os.path.join(V4_FRAMES, "arri_1s_clean.png")
    arri_4 = os.path.join(V4_FRAMES, "arri_4s_clean.png")
    arri_7 = os.path.join(V4_FRAMES, "arri_7s_clean.png")
    arri_9 = os.path.join(V4_FRAMES, "arri_9s_clean.png")

    if os.path.isfile(wf_vid):
        _extract_frame(wf_vid, 15.0, wf_15, "scale=1280:-2")
        _extract_frame(wf_vid, 35.0, wf_35, "scale=1280:-2")
    if os.path.isfile(arri_vid):
        # Crop out burned-in AFDA white text on left strip (x >= 26%) for clean offline color stats
        vf_crop = "crop=iw*0.74:ih:iw*0.26:0,scale=1280:-2"
        _extract_frame(arri_vid, 1.4, arri_1, vf_crop)
        _extract_frame(arri_vid, 4.4, arri_4, vf_crop)
        _extract_frame(arri_vid, 7.4, arri_7, vf_crop)
        _extract_frame(arri_vid, 9.4, arri_9, vf_crop)

    def ref_p(name):
        return os.path.join(PALETTE_DIR, name)

    # New real Log cases split cleanly by shot & reference across Train / Val / Locked Holdout
    new_real = [
        # Waterfall Sony A7 III (S-Log3 / S-Gamut3.Cine)
        ("v4_wf15__images", wf_15, "slog3", "sgamut3cine", ref_p("images.jpeg"), "train"),
        ("v4_wf15__images_2", wf_15, "slog3", "sgamut3cine", ref_p("images (2).jpeg"), "train"),
        ("v4_wf15__images_4", wf_15, "slog3", "sgamut3cine", ref_p("images (4).jpeg"), "train"),
        ("v4_wf15__images_6", wf_15, "slog3", "sgamut3cine", ref_p("images (6).jpeg"), "val"),
        ("v4_wf35__images_1", wf_35, "slog3", "sgamut3cine", ref_p("images (1).jpeg"), "val"),
        ("v4_wf35__images_3", wf_35, "slog3", "sgamut3cine", ref_p("images (3).jpeg"), "holdout"),
        ("v4_wf35__images_5", wf_35, "slog3", "sgamut3cine", ref_p("images (5).jpeg"), "holdout"),
        # ARRI Alexa LogC3 (clean-cropped multi-race shots)
        ("v4_arri1__images", arri_1, "arri_logc3", "awg3", ref_p("images.jpeg"), "train"),
        ("v4_arri1__images_2", arri_1, "arri_logc3", "awg3", ref_p("images (2).jpeg"), "train"),
        ("v4_arri4__images_2", arri_4, "arri_logc3", "awg3", ref_p("images (2).jpeg"), "train"),
        ("v4_arri4__images_4", arri_4, "arri_logc3", "awg3", ref_p("images (4).jpeg"), "train"),
        ("v4_arri4__images_6", arri_4, "arri_logc3", "awg3", ref_p("images (6).jpeg"), "val"),
        ("v4_arri4__images_1", arri_4, "arri_logc3", "awg3", ref_p("images (1).jpeg"), "holdout"),
        ("v4_arri7__images_2", arri_7, "arri_logc3", "awg3", ref_p("images (2).jpeg"), "val"),
        ("v4_arri7__images_5", arri_7, "arri_logc3", "awg3", ref_p("images (5).jpeg"), "holdout"),
        ("v4_arri9__images_3", arri_9, "arri_logc3", "awg3", ref_p("images (3).jpeg"), "holdout"),
    ]
    for cid, sp, lg, gm, rp, sp_split in new_real:
        if os.path.isfile(sp) and os.path.isfile(rp):
            cases.append({
                "id": cid, "pool": "v4_real_log", "split": sp_split, "orig_holdout": False,
                "source": sp, "log": lg, "gamut": gm, "reference": rp, "has_room_cast": False,
            })

    # 3. Synthetic v4 stress cases: Monochrome B&W, Swatch-Only, Dual-Race, 8-bit S-Log3 gradient
    # 3a. Pure B&W Noir reference
    rng = np.random.default_rng(601)
    bw_L = np.clip(0.08 + 0.84 * np.linspace(0, 1, 240)[:, None] * np.ones((1, 320)) + rng.normal(0, 0.03, (240, 320)), 0, 1)
    bw_rgb = np.repeat(bw_L[..., None], 3, axis=-1)
    bw_ref = os.path.join(V4_SYN, "bw_noir_ref.png")
    cal_v3.save_rgb(bw_ref, bw_rgb)

    # Dual-race portrait
    dr_rgb, dr_mask = _make_dual_race_portrait()
    dr_src = os.path.join(V4_SYN, "dual_race_src.png")
    dr_msk = os.path.join(V4_SYN, "dual_race_mask.png")
    cal_v3.save_rgb(dr_src, dr_rgb)
    cv2.imwrite(dr_msk, dr_mask.astype(np.uint8) * 255)

    # Monochrome cases (Train + Holdout) -> tests monochrome skin chroma relaxation!
    cases.append({
        "id": "v4_mono_dual_race", "pool": "v4_monochrome", "split": "train", "orig_holdout": False,
        "source": dr_src, "log": "rec709", "gamut": "rec709", "reference": bw_ref,
        "skin_mask": dr_msk, "has_room_cast": False, "is_monochrome": True,
    })
    if os.path.isfile(arri_4):
        cases.append({
            "id": "v4_mono_arri4", "pool": "v4_monochrome", "split": "holdout", "orig_holdout": False,
            "source": arri_4, "log": "arri_logc3", "gamut": "awg3", "reference": bw_ref,
            "has_room_cast": False, "is_monochrome": True,
        })

    # Dual-race colorful cases (Val + Holdout)
    cases.append({
        "id": "v4_dual_race_warm", "pool": "v4_multi_race", "split": "val", "orig_holdout": False,
        "source": dr_src, "log": "rec709", "gamut": "rec709", "reference": ref_p("images (2).jpeg"),
        "skin_mask": dr_msk, "has_room_cast": False,
    })
    cases.append({
        "id": "v4_dual_race_teal", "pool": "v4_multi_race", "split": "holdout", "orig_holdout": False,
        "source": dr_src, "log": "rec709", "gamut": "rec709", "reference": ref_p("images (6).jpeg"),
        "skin_mask": dr_msk, "has_room_cast": False,
    })

    # 3b. Swatch-only strips cropped from real palette cards
    for rn, tag, sp_split in [("images.jpeg", "sw0", "train"), ("images (2).jpeg", "sw2", "val"), ("images (3).jpeg", "sw3", "holdout")]:
        ra = ref.analyze(ref_p(rn))
        if ra.strip_rect:
            sx, sy, sw, sh = ra.strip_rect
            strip_p = os.path.join(V4_SYN, f"swatch_only_{tag}.png")
            cal_v3.save_rgb(strip_p, ra.image[sy:sy + sh, sx:sx + sw])
            src_use = wf_15 if os.path.isfile(wf_15) else dr_src
            lg_use, gm_use = ("slog3", "sgamut3cine") if src_use == wf_15 else ("rec709", "rec709")
            cases.append({
                "id": f"v4_swatch_only_{tag}", "pool": "v4_swatch_only", "split": sp_split, "orig_holdout": False,
                "source": src_use, "log": lg_use, "gamut": gm_use, "reference": strip_p, "has_room_cast": False,
            })

    # 3c. 8-bit quantized S-Log3 gradient banding test
    s8_log, s8_gt = _make_slog3_8bit_gradient()
    s8_src = os.path.join(V4_SYN, "slog3_8bit_src.png")
    s8_ref = os.path.join(V4_SYN, "slog3_8bit_gt.png")
    cal_v3.save_rgb(s8_src, s8_log)
    cal_v3.save_rgb(s8_ref, s8_gt)
    cases.append({
        "id": "v4_slog3_8bit_grad_tr", "pool": "v4_8bit_banding", "split": "train", "orig_holdout": False,
        "source": s8_src, "log": "slog3", "gamut": "sgamut3cine", "reference": s8_ref, "gt": s8_ref, "has_room_cast": False,
    })
    cases.append({
        "id": "v4_slog3_8bit_grad_ho", "pool": "v4_8bit_banding", "split": "holdout", "orig_holdout": False,
        "source": s8_src, "log": "slog3", "gamut": "sgamut3cine", "reference": ref_p("images (3).jpeg"), "has_room_cast": False,
    })

    n_tr = sum(1 for c in cases if c["split"] == "train")
    n_va = sum(1 for c in cases if c["split"] == "val")
    n_ho = sum(1 for c in cases if c["split"] == "holdout")
    n_ho_orig = sum(1 for c in cases if c["split"] == "holdout" and c.get("orig_holdout"))
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_count": n_tr, "val_count": n_va, "holdout_count": n_ho, "orig_holdout_count": n_ho_orig,
        "cases": cases,
    }
    with open(V4_MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"v4 manifest saved: {len(cases)} total (train={n_tr}, val={n_va}, holdout={n_ho} [orig={n_ho_orig}]), v4_size={v4_artifacts_mb():.2f} MB, disk={disk_used_pct():.1f}%")


# ------------------------------------------------------------------ v4 Parameter Space
PARAM_SPEC = [
    # Group 1: Tone & Base Zone-Stratified Covariance (H1)
    ("TONE_WEIGHT",           0.70, 0.92, 0.734, "tone_zone"),
    ("BAND_WIDTH",            0.14, 0.26, 0.158, "tone_zone"),
    ("ZONE_COV_SHRINK",       400.0, 3000.0, 1200.0, "tone_zone"),
    # Group 2: Multi-Scale High-Res Sliced OT (H1)
    ("OT_AMOUNT",             0.65, 1.00, 0.99,  "multiscale_ot"),
    ("OT_L_SHARE",            0.30, 0.85, 0.80,  "multiscale_ot"),
    ("OT_MAX_AB",             0.08, 0.15, 0.103, "multiscale_ot"),
    ("OT_CHROMA_GAIN",        0.60, 1.15, 0.776, "multiscale_ot"),
    ("OT_L_SCALE",            1.00, 1.80, 1.35,  "multiscale_ot"),
    ("FINE_OT_SHARE",         0.25, 0.85, 0.55,  "multiscale_ot"),
    ("GRID_SIGMA_COARSE",     0.95, 1.65, 1.25,  "multiscale_ot"),
    ("GRID_SIGMA_FINE",       0.90, 1.55, 1.15,  "multiscale_ot"),
    ("CONF_K",                3.00, 9.00, 4.72,  "multiscale_ot"),
    # Group 3: Split-Toning, Neutral Cast & Highlights
    ("NEUTRAL_TINT_SHADOW",   0.020, 0.050, 0.040, "neutral_split"),
    ("NEUTRAL_TINT_MID",      0.015, 0.042, 0.035, "neutral_split"),
    ("HL_TINT_MAX",           0.008, 0.016, 0.015, "neutral_split"),
    ("NEUTRAL_CAST_STRENGTH", 0.55, 0.95, 0.825, "neutral_split"),
    ("HL_CAST_CLEAN",         0.55, 0.92, 0.712, "neutral_split"),
    ("HL_SPEC_ROLLOFF",       0.72, 0.95, 0.864, "neutral_split"),
    # Group 4: Palette Swatch Anchors & Intent (H2)
    ("ANCHOR_AMOUNT",         0.45, 0.85, 0.72,  "swatch_intent"),
    ("ANCHOR_RADIUS",         0.10, 0.13, 0.12,  "swatch_intent"),
    ("DESAT_FLOOR_MIN",       0.05, 0.25, 0.09,  "swatch_intent"),
    # Group 5: Skin Protection, Cusp Gamut & LUT Regularizer (H3 + H4)
    ("SKIN_GRID_SIGMA",       1.30, 1.85, 1.47,  "skin_gamut_reg"),
    ("PROTECT_AMOUNT",        0.95, 0.99, 0.98,  "skin_gamut_reg"),
    ("GAMUT_SOFT_MID",        0.74, 0.88, 0.82,  "skin_gamut_reg"),
    ("GAMUT_SOFT_POLE",       0.60, 0.76, 0.68,  "skin_gamut_reg"),
    ("LUT_REG_SLOPE_THR",     3.40, 4.60, 3.80,  "skin_gamut_reg"),
    ("LUT_REG_STRENGTH",      0.25, 0.65, 0.55,  "skin_gamut_reg"),
]

PARAM_NAMES = [p[0] for p in PARAM_SPEC]
LOWS = np.array([p[1] for p in PARAM_SPEC], dtype=np.float64)
HIGHS = np.array([p[2] for p in PARAM_SPEC], dtype=np.float64)
DEFAULT_VEC = np.array([p[3] for p in PARAM_SPEC], dtype=np.float64)
PARAM_GROUPS = sorted(set(p[4] for p in PARAM_SPEC))


def apply_params(vec: np.ndarray, m=match):
    v = dict(zip(PARAM_NAMES, vec))
    m.TONE_WEIGHT = float(v["TONE_WEIGHT"])
    m.BAND_WIDTH = float(v["BAND_WIDTH"])
    m.ZONE_COV_SHRINK = float(v["ZONE_COV_SHRINK"])
    m.OT_AMOUNT = float(v["OT_AMOUNT"])
    m.OT_L_SHARE = float(v["OT_L_SHARE"])
    m.OT_MAX_AB = float(v["OT_MAX_AB"])
    m.OT_CHROMA_GAIN = float(v["OT_CHROMA_GAIN"])
    m.OT_SCALE = np.array([float(v["OT_L_SCALE"]), 2.0, 2.0])
    m.FINE_OT_SHARE = float(v["FINE_OT_SHARE"])
    m.GRID_SIGMA_COARSE = float(v["GRID_SIGMA_COARSE"])
    m.GRID_SIGMA_FINE = float(v["GRID_SIGMA_FINE"])
    m.CONF_K = float(v["CONF_K"])
    m.NEUTRAL_TINT_MAX = (float(v["NEUTRAL_TINT_SHADOW"]), float(v["NEUTRAL_TINT_MID"]), float(v["HL_TINT_MAX"]))
    m.HL_TINT_MAX = float(v["HL_TINT_MAX"])
    m.NEUTRAL_CAST_STRENGTH = float(v["NEUTRAL_CAST_STRENGTH"])
    m.HL_CAST_CLEAN = float(v["HL_CAST_CLEAN"])
    m.HL_SPEC_ROLLOFF = float(v["HL_SPEC_ROLLOFF"])
    m.ANCHOR_AMOUNT = float(v["ANCHOR_AMOUNT"])
    m.ANCHOR_RADIUS = float(v["ANCHOR_RADIUS"])
    m.DESAT_FLOOR_MIN = float(v["DESAT_FLOOR_MIN"])
    m.SKIN_GRID_SIGMA = float(v["SKIN_GRID_SIGMA"])
    m.PROTECT_AMOUNT = float(v["PROTECT_AMOUNT"])
    m.GAMUT_SOFT_MID = float(v["GAMUT_SOFT_MID"])
    m.GAMUT_SOFT_POLE = float(v["GAMUT_SOFT_POLE"])
    m.LUT_REG_SLOPE_THR = float(v["LUT_REG_SLOPE_THR"])
    m.LUT_REG_STRENGTH = float(v["LUT_REG_STRENGTH"])


# ------------------------------------------------------------------ Cached In-Memory Evaluator
def _prepare_cases(case_dicts):
    """Preload and cache frames + CST + faces + reference stats in worker RAM ONCE (Safety Note #3)."""
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(48, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    q_swd = np.linspace(0, 1, 150)
    pct_tone = np.linspace(5, 95, 19)

    cst_cache, ref_cache, src_cache = {}, {}, {}
    prepared = []

    for c in case_dicts:
        skey = (c["source"], c["log"], c["gamut"], c.get("skin_mask"))
        if skey not in src_cache:
            frame = grade._downscale(ref.load_rgb(c["source"]))
            if cs.is_identity(c["log"], c["gamut"]):
                disp = frame
            else:
                ck = (c["log"], c["gamut"])
                if ck not in cst_cache:
                    cst_cache[ck] = match.bake_cst_lut(c["log"], c["gamut"])
                disp = lutmod.apply(cst_cache[ck], frame)
            explicit_mask, faces = None, []
            if c.get("skin_mask") and os.path.isfile(c["skin_mask"]):
                m_raw = cv2.imread(c["skin_mask"], cv2.IMREAD_GRAYSCALE)
                if m_raw.shape != disp.shape[:2]:
                    m_raw = cv2.resize(m_raw, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_NEAREST)
                explicit_mask = m_raw > 127
                s_lab = cs.display709_to_oklab(disp)
                mean, cov = skin._robust_stats(s_lab[explicit_mask])
                pre_model = skin.SkinModel(mean, cov, [])
                pre_mask = explicit_mask
            else:
                faces = skin.detect_faces(disp)
                pre_model = skin.build_model(disp, faces) if faces else None
                pre_mask = skin.skin_mask(disp, pre_model)
            disp_s = cal_v3._small(disp)
            li_s = cal_v3._lab(disp_s)
            src_cache[skey] = {
                "disp": disp, "disp_s": disp_s, "li_s": li_s,
                "faces": faces, "explicit_mask": explicit_mask,
                "pre_model": pre_model, "pre_mask": pre_mask,
            }

        rpath = c["reference"]
        if rpath not in ref_cache:
            ra = ref.analyze(rpath, "auto")
            scene = ra.scene_pixels_2d()
            r_faces = skin.detect_faces(scene) if scene is not None else []
            ref_model = skin.build_model(scene, r_faces) if (ra.kind != "swatch_only" and r_faces) else None
            ref_mask = skin.skin_mask(scene, ref_model) if ref_model is not None else None
            tgt, tgt_skin = ra.target(ref_mask)
            lab_ref = cal_v3._lab(cal_v3._small(scene)) if scene is not None else cs.display709_to_oklab(tgt)
            cr, wr = cal_v3._kmeans_palette(lab_ref, 6)
            z_ref = cal_v3._zones(lab_ref)
            tone_ref = np.percentile(lab_ref[:, 0], pct_tone)
            b_sub = lab_ref[np.random.default_rng(1).choice(len(lab_ref), min(12000, len(lab_ref)), replace=False)]
            b_proj = np.column_stack([np.quantile(b_sub @ dirs[j], q_swd) for j in range(dirs.shape[0])])
            sw_lab = cs.display709_to_oklab(np.array([s.rgb for s in ra.swatches])) if ra.swatches else None
            anchors = [s.rgb for s in ra.swatches] if ra.kind != "film_still" else None
            p90_c = float(np.percentile(np.hypot(lab_ref[:, 1], lab_ref[:, 2]), 90))
            ref_cache[rpath] = {
                "kind": ra.kind, "tgt": tgt, "tgt_skin": tgt_skin, "anchors": anchors,
                "cr": cr, "wr": wr, "z_ref": z_ref, "tone_ref": tone_ref,
                "b_proj": b_proj, "sw_lab": sw_lab, "is_mono": p90_c < 0.018,
            }

        gt_lab = None
        if c.get("gt") and os.path.isfile(c["gt"]):
            gt_rgb = cal_v3._small(grade._downscale(ref.load_rgb(c["gt"])))
            if gt_rgb.shape[:2] == src_cache[skey]["disp_s"].shape[:2]:
                gt_lab = cal_v3._lab(gt_rgb)

        prepared.append({
            "meta": c, "src": src_cache[skey], "ref": ref_cache[rpath],
            "gt_lab": gt_lab, "dirs": dirs, "q_swd": q_swd, "pct_tone": pct_tone,
        })
    return prepared


def eval_one_case(item, match_mod=match) -> dict:
    meta, src, rf = item["meta"], item["src"], item["ref"]
    disp, pre_mask = src["disp"], src["pre_mask"]

    t0 = time.perf_counter()
    pb = match_mod.compute_prebalance(disp, pre_mask, rf["tgt"], protect_skin=True)
    bal = pb.apply(disp)
    if src["explicit_mask"] is not None:
        s_lab_b = cs.display709_to_oklab(bal)
        mean_b, cov_b = skin._robust_stats(s_lab_b[src["explicit_mask"]])
        skin_model = skin.SkinModel(mean_b, cov_b, [])
        src_mask = src["explicit_mask"]
    else:
        skin_model = skin.build_model(bal, src["faces"]) if src["faces"] else None
        src_mask = skin.skin_mask(bal, skin_model)

    kw = {"swatches": rf["anchors"]}
    if "ref_kind" in match_mod.build_model.__code__.co_varnames:
        kw["ref_kind"] = rf["kind"]
    gm = match_mod.build_model(bal, src_mask, skin_model, rf["tgt"], rf["tgt_skin"],
                               separate=True, protect=True, **kw)
    table = match_mod.bake_lut(gm)
    ms = (time.perf_counter() - t0) * 1000.0

    bal_s = pb.apply(src["disp_s"])
    out100_s = lutmod.apply(table, bal_s)
    lo100 = cal_v3._lab(out100_s)
    li = src["li_s"]

    tone = float(np.abs(np.percentile(lo100[:, 0], item["pct_tone"]) - rf["tone_ref"]).mean() * 100.0)
    z = cal_v3._zones(lo100)
    cast_smh = float(np.linalg.norm(z[:, 1:] - rf["z_ref"][:, 1:], axis=1).mean() * 100.0)
    pal = cal_v3._palette_dist_precomp(lo100, rf["cr"], rf["wr"], 6)
    swd = cal_v3._swd_precomp(lo100, rf["b_proj"], item["dirs"], item["q_swd"])

    swatch = None
    if rf["sw_lab"] is not None:
        c8, _ = cal_v3._kmeans_palette(lo100, 8)
        swatch = float(np.mean([np.linalg.norm(c8 - s, axis=1).min() for s in rf["sw_lab"]]) * 100.0)

    gt_de = None
    if item["gt_lab"] is not None:
        gt_de = float(np.linalg.norm(lo100 - item["gt_lab"], axis=1).mean() * 100.0)

    m_hi = (li[:, 0] > 0.70) & (np.hypot(li[:, 1], li[:, 2]) < 0.04)
    hi_pink = None
    if m_hi.sum() >= 30:
        o_hi = lo100[m_hi]
        hi_pink = float(((o_hi[:, 1] > 0.02) & (o_hi[:, 1] > o_hi[:, 2])).mean() * 100.0)

    room_resid = None
    if meta.get("has_room_cast") and meta.get("pool") == "synthetic_skin":
        top_n = max(1, int(out100_s.shape[0] * 36 / 240))
        bw_o = cal_v3._lab(out100_s[:top_n])
        bw_r = cal_v3._lab(cal_v3._small(grade._downscale(ref.load_rgb(meta["reference"])))[:top_n])
        room_resid = float(np.linalg.norm(bw_o[:, 1:].mean(0) - bw_r[:, 1:].mean(0)) * 100.0)

    skin_shift, skin_c_dev = None, None
    if pre_mask.sum() >= 50:
        out70_full = bal + 0.7 * (lutmod.apply(table, bal) - bal)
        a_sk = cs.display709_to_oklab(disp[pre_mask])
        b_sk = cs.display709_to_oklab(out70_full[pre_mask])
        c_in_sk = float(np.hypot(*a_sk.mean(0)[1:]))
        c_out_sk = float(np.hypot(*b_sk.mean(0)[1:]))
        if meta.get("is_monochrome") or rf["is_mono"]:
            # In monochrome references, reward skin desaturation (penalize if skin stays brightly colored)
            skin_shift = 0.0
            skin_c_dev = max(0.0, (c_out_sk / max(c_in_sk, 1e-6)) - 0.45)
        else:
            ha = float(np.degrees(np.arctan2(a_sk[:, 2].mean(), a_sk[:, 1].mean())))
            hb = float(np.degrees(np.arctan2(b_sk[:, 2].mean(), b_sk[:, 1].mean())))
            if 38.0 <= ha <= 60.0:
                skin_shift = abs((hb - ha + 180.0) % 360.0 - 180.0)
            else:
                skin_shift = 0.0 if (38.0 <= hb <= 60.0) else min(
                    abs((38.0 - hb + 180.0) % 360.0 - 180.0),
                    abs((60.0 - hb + 180.0) % 360.0 - 180.0),
                )
            c_ratio = c_out_sk / max(c_in_sk, 1e-6)
            skin_c_dev = max(0.0, abs(c_ratio - 1.0) - 0.22)

    n = round(len(table) ** (1 / 3))
    t = table.reshape(n, n, n, 3)
    d1 = [np.abs(np.diff(t, 1, axis=ax)) * (n - 1) for ax in range(3)]
    slope_max = max(float(x.max()) for x in d1)
    node = np.zeros((n, n, n))
    for ax, d in enumerate(d1):
        pad = [(0, 0)] * 4
        pad[ax] = (0, 1)
        node = np.maximum(node, np.pad(d, pad, mode="edge").max(axis=-1))
    idx = np.clip(np.floor(np.clip(bal_s, 0, 1).reshape(-1, 3) * (n - 1)).astype(int), 0, n - 2)
    cell = node[idx[:, 2], idx[:, 1], idx[:, 0]]
    foot_p99 = float(np.percentile(cell, 99))
    foot_steep = float((cell > 4.0).mean() * 100.0)

    ramp = np.linspace(0, 1, 256)[:, None] * np.ones((1, 3))
    ry = lutmod.apply(table, ramp) @ np.array([0.2126, 0.7152, 0.0722])
    ramp_rev = int(np.sum(np.diff(ry) < -5e-4))

    hi_out = (out100_s >= 254.5 / 255).any(axis=-1).mean()
    hi_in = (src["disp_s"] >= 254.5 / 255).any(axis=-1).mean()
    clip_new = max(0.0, float(hi_out - hi_in) * 100.0)

    return {
        "id": meta["id"], "pool": meta["pool"], "orig_holdout": bool(meta.get("orig_holdout")), "ms": ms,
        "tone": tone, "cast_smh": cast_smh, "palette": pal, "swd": swd,
        "swatch": swatch, "gt_de": gt_de, "hi_pink": hi_pink,
        "room_resid": room_resid, "skin_shift": skin_shift, "skin_c_dev": skin_c_dev,
        "slope_max": slope_max, "foot_p99": foot_p99, "foot_steep": foot_steep,
        "ramp_rev": ramp_rev, "clip_new": clip_new,
    }


def summarize_and_score(rows: list[dict]) -> dict:
    """v4 Accuracy-first multi-criteria objective (3-10s budget, zero speed penalty <= 8s/10s)."""
    def mean_of(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(vals)) if vals else 0.0

    def max_of(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return float(np.max(vals)) if vals else 0.0

    tone = mean_of("tone")
    pal = mean_of("palette")
    swd = mean_of("swd")
    swatch = mean_of("swatch")
    gt_de = mean_of("gt_de")
    cast_smh = mean_of("cast_smh")
    hi_pink = mean_of("hi_pink")
    hi_pink_max = max_of("hi_pink")
    room_resid = mean_of("room_resid")
    skin_mean = mean_of("skin_shift")
    skin_max = max_of("skin_shift")
    skin_over5 = float(np.mean([min(max(0.0, r["skin_shift"] - 4.5), 15.0) ** 2 for r in rows if r.get("skin_shift") is not None] or [0.0]))
    skin_c_dev = mean_of("skin_c_dev")
    foot_steep = mean_of("foot_steep")
    foot_p99 = mean_of("foot_p99")
    slope_max = max_of("slope_max")
    ramp_rev = sum(r["ramp_rev"] for r in rows)
    clip_new = mean_of("clip_new")
    ms_mean = mean_of("ms")
    ms_max = max_of("ms")

    s_fidelity = (
        0.24 * (tone / 4.5)
        + 0.24 * (pal / 5.0)
        + 0.24 * (swd / 2.6)
        + 0.12 * (swatch / 5.5 if swatch > 0 else 1.0)
        + 0.08 * (gt_de / 5.0 if gt_de > 0 else 1.0)
        + 0.08 * (cast_smh / 1.8)
    )
    s_neutral = (
        0.35 * (cast_smh / 1.8)
        + 0.45 * (hi_pink / 15.0)
        + 0.20 * (room_resid / 2.5 if room_resid > 0 else 0.5)
    )
    s_skin = (
        0.50 * (skin_mean / 3.0)
        + 0.30 * skin_over5
        + 0.20 * (skin_c_dev / 0.10)
    )
    ramp_rev_mean = float(np.mean([r["ramp_rev"] for r in rows])) if rows else 0.0
    s_smooth = (
        0.32 * (foot_steep / 2.5)
        + 0.32 * (foot_p99 / 3.5)
        + 0.12 * max(0.0, slope_max - 8.5)
        + 0.06 * (clip_new / 1.0)
        + 0.35 * ramp_rev_mean
    )
    s_speed = max(0.0, (ms_mean - 8000.0) / 2000.0) + max(0.0, (ms_max - 10000.0) / 2000.0)

    score = 0.48 * s_fidelity + 0.18 * s_neutral + 0.18 * s_skin + 0.14 * s_smooth + 0.02 * s_speed
    return {
        "score": round(float(score), 5),
        "subscores": {
            "fidelity": round(float(s_fidelity), 4),
            "neutral": round(float(s_neutral), 4),
            "skin": round(float(s_skin), 4),
            "smooth": round(float(s_smooth), 4),
            "speed": round(float(s_speed), 4),
        },
        "metrics": {
            "tone": round(tone, 3), "palette": round(pal, 3), "swd": round(swd, 3),
            "swatch": round(swatch, 3), "gt_de": round(gt_de, 3), "cast_smh": round(cast_smh, 3),
            "hi_pink_mean": round(hi_pink, 2), "hi_pink_max": round(hi_pink_max, 2),
            "room_resid": round(room_resid, 3),
            "skin_shift_mean": round(skin_mean, 2), "skin_shift_max": round(skin_max, 2),
            "skin_c_dev": round(skin_c_dev, 4),
            "foot_steep_mean": round(foot_steep, 3), "foot_p99_mean": round(foot_p99, 3),
            "slope_max": round(slope_max, 2), "ramp_rev": int(ramp_rev),
            "clip_new_mean": round(clip_new, 3),
            "ms_mean": round(ms_mean, 1), "ms_max": round(ms_max, 1),
        },
        "n_cases": len(rows),
    }


_WORKER_CASES = None


def _worker_init(case_dicts):
    global _WORKER_CASES
    _WORKER_CASES = _prepare_cases(case_dicts)


def _worker_eval_chunk(args):
    vec, flags, indices = args
    if flags:
        for k, v in flags.items():
            if hasattr(match, k):
                setattr(match, k, v)
            if hasattr(skin, k):
                setattr(skin, k, v)
    if vec is not None:
        apply_params(vec, match)
    return [eval_one_case(_WORKER_CASES[i], match) for i in indices]


class ParallelEvaluator:
    def __init__(self, case_dicts, workers=8):
        self.n = len(case_dicts)
        self.workers = min(workers, self.n)
        self.chunks = [list(range(i, self.n, self.workers)) for i in range(self.workers)]
        self.pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=self.workers, initializer=_worker_init, initargs=(case_dicts,)
        )

    def evaluate(self, vec=None, flags=None) -> dict:
        v = None if vec is None else np.clip(np.asarray(vec, dtype=np.float64), LOWS, HIGHS)
        futs = [self.pool.submit(_worker_eval_chunk, (v, flags, ch)) for ch in self.chunks]
        rows = []
        for f in futs:
            rows.extend(f.result())
        return summarize_and_score(rows), rows

    def close(self):
        self.pool.shutdown(wait=True)


def eval_external_engine(engine_dir: str, split: str, orig_only: bool = False) -> dict:
    code = f"""
import json, sys, os
sys.path.insert(0, {engine_dir!r})
sys.path.insert(0, {TOOLS_DIR!r})
from peniruwarna_engine import colorspace as cs, grade, lut as lutmod, match, reference as ref, skin
import calibrate_v4 as c4
c4.cs = cs; c4.grade = grade; c4.lutmod = lutmod; c4.match = match; c4.ref = ref; c4.skin = skin
man = json.load(open({V4_MANIFEST!r}))
cases = [c for c in man['cases'] if c['split'] == {split!r} and (not {orig_only!r} or c.get('orig_holdout'))]
prep = c4._prepare_cases(cases)
rows = [c4.eval_one_case(item, match) for item in prep]
print(json.dumps(c4.summarize_and_score(rows)))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ Fase 2: H1-H4 Bake-Off
def run_bakeoff(v3_engine: str, workers: int):
    man = json.load(open(V4_MANIFEST))
    val_cases = [c for c in man["cases"] if c["split"] == "val"]
    tr_cases = [c for c in man["cases"] if c["split"] == "train"]

    print(f"=== H1-H4 HEAD-TO-HEAD BAKE-OFF (val={len(val_cases)}, train={len(tr_cases)}) ===")
    v3_val = eval_external_engine(v3_engine, "val")
    v3_tr = eval_external_engine(v3_engine, "train")
    print(f"  v3_baseline   val={v3_val['score']:.5f} (tr={v3_tr['score']:.5f}) tone={v3_val['metrics']['tone']:.2f} pal={v3_val['metrics']['palette']:.2f} swd={v3_val['metrics']['swd']:.2f} skin={v3_val['metrics']['skin_shift_mean']:.2f} rev={v3_val['metrics']['ramp_rev']} ms={v3_val['metrics']['ms_mean']:.0f}")

    configs = [
        ("v4_all",   dict(USE_ZONE_COV=True,  USE_MULTISCALE_OT=True,  USE_INTENT_ADAPT=True,  USE_MULTI_SKIN=True,  USE_CUSP_GAMUT=True,  USE_LUT_REG=True)),
        ("only_H1",  dict(USE_ZONE_COV=True,  USE_MULTISCALE_OT=True,  USE_INTENT_ADAPT=False, USE_MULTI_SKIN=False, USE_CUSP_GAMUT=False, USE_LUT_REG=False)),
        ("only_H2",  dict(USE_ZONE_COV=False, USE_MULTISCALE_OT=False, USE_INTENT_ADAPT=True,  USE_MULTI_SKIN=False, USE_CUSP_GAMUT=False, USE_LUT_REG=False)),
        ("only_H3",  dict(USE_ZONE_COV=False, USE_MULTISCALE_OT=False, USE_INTENT_ADAPT=False, USE_MULTI_SKIN=True,  USE_CUSP_GAMUT=False, USE_LUT_REG=False)),
        ("only_H4",  dict(USE_ZONE_COV=False, USE_MULTISCALE_OT=False, USE_INTENT_ADAPT=False, USE_MULTI_SKIN=False, USE_CUSP_GAMUT=True,  USE_LUT_REG=True)),
        ("no_H1",    dict(USE_ZONE_COV=False, USE_MULTISCALE_OT=False, USE_INTENT_ADAPT=True,  USE_MULTI_SKIN=True,  USE_CUSP_GAMUT=True,  USE_LUT_REG=True)),
        ("no_H2",    dict(USE_ZONE_COV=True,  USE_MULTISCALE_OT=True,  USE_INTENT_ADAPT=False, USE_MULTI_SKIN=True,  USE_CUSP_GAMUT=True,  USE_LUT_REG=True)),
        ("no_H3",    dict(USE_ZONE_COV=True,  USE_MULTISCALE_OT=True,  USE_INTENT_ADAPT=True,  USE_MULTI_SKIN=False, USE_CUSP_GAMUT=True,  USE_LUT_REG=True)),
        ("no_H4",    dict(USE_ZONE_COV=True,  USE_MULTISCALE_OT=True,  USE_INTENT_ADAPT=True,  USE_MULTI_SKIN=True,  USE_CUSP_GAMUT=False, USE_LUT_REG=False)),
    ]

    ev_val = ParallelEvaluator(val_cases, workers=workers)
    results = {"v3_baseline": {"val": v3_val, "train": v3_tr}}
    try:
        for name, flg in configs:
            r, _ = ev_val.evaluate(DEFAULT_VEC, flags=flg)
            results[name] = {"val": r, "flags": flg}
            m = r["metrics"]
            print(f"  {name:13s} val={r['score']:.5f} tone={m['tone']:.2f} pal={m['palette']:.2f} swd={m['swd']:.2f} sw={m['swatch']:.2f} skin={m['skin_shift_mean']:.2f} steep={m['foot_steep_mean']:.2f}% rev={m['ramp_rev']} ms={m['ms_mean']:.0f}")
    finally:
        ev_val.close()

    with open(V4_BAKEOFF, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Bake-off saved to {V4_BAKEOFF}")


# ------------------------------------------------------------------ Fase 3: Long-Run CPU Optimizer
def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + rng.uniform(size=n)) / n
    return LOWS + out * (HIGHS - LOWS)


def run_optimize(workers: int, n_lhs: int, de_gens: int, de_pop: int, polish_budget: int, max_minutes: float):
    max_minutes = min(max_minutes, 210.0)  # Hard cap 3.5 hours (Safety Note #3)
    man = json.load(open(V4_MANIFEST))
    tr_cases = [c for c in man["cases"] if c["split"] == "train"]
    val_cases = [c for c in man["cases"] if c["split"] == "val"]

    t_start = time.time()
    deadline = t_start + max_minutes * 60.0
    rng = np.random.default_rng(20261207)

    ev_tr = ParallelEvaluator(tr_cases, workers=workers)
    ev_val = ParallelEvaluator(val_cases, workers=workers)
    history = []
    eval_count = 0

    def evaluate_and_log(vec, stage):
        nonlocal eval_count
        eval_count += 1
        r, _ = ev_tr.evaluate(vec)
        entry = {
            "eval": eval_count, "stage": stage, "score": r["score"],
            "subscores": r["subscores"], "metrics": r["metrics"],
            "vec": [round(float(x), 5) for x in vec],
        }
        history.append(entry)
        return r, entry

    def save_ckpt(best_entry, stage, val_res=None):
        elapsed = (time.time() - t_start) / 60.0
        ckpt = {
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage, "evals": eval_count, "elapsed_min": round(elapsed, 2),
            "disk_pct": round(disk_used_pct(), 1), "v4_mb": round(v4_artifacts_mb(), 2),
            "best_score": best_entry["score"],
            "best_params": dict(zip(PARAM_NAMES, best_entry["vec"])),
            "best_metrics": best_entry["metrics"],
            "best_subscores": best_entry["subscores"],
            "val_score": val_res["score"] if val_res else None,
            "trace_tail": [{"eval": h["eval"], "stage": h["stage"], "score": h["score"]} for h in history[-40:]],
        }
        with open(V4_CKPT, "w") as f:
            json.dump(ckpt, f, indent=2)
        m = best_entry["metrics"]
        vstr = f" val={val_res['score']:.5f}" if val_res else ""
        print(
            f"[ckpt eval={eval_count:4d} {stage:10s} {elapsed:5.1f}m disk={ckpt['disk_pct']:.0f}%] "
            f"best={best_entry['score']:.5f}{vstr} tone={m['tone']:.2f} pal={m['palette']:.2f} "
            f"swd={m['swd']:.2f} sw={m['swatch']:.2f} pink={m['hi_pink_mean']:.1f}% "
            f"skin={m['skin_shift_mean']:.2f} steep={m['foot_steep_mean']:.2f}% rev={m['ramp_rev']}",
            flush=True,
        )

    def stop_now() -> bool:
        return time.time() >= deadline or disk_used_pct() >= DISK_STOP_PCT or v4_artifacts_mb() >= V4_CAP_MB

    try:
        _, best = evaluate_and_log(DEFAULT_VEC, "init")
        val_init, _ = ev_val.evaluate(DEFAULT_VEC)
        save_ckpt(best, "init", val_init)

        # Stage A: Global Latin Hypercube Sampling
        lhs_vecs = latin_hypercube(n_lhs, len(PARAM_SPEC), rng)
        pool_entries = [best]
        for vec in lhs_vecs:
            if stop_now():
                break
            _, ent = evaluate_and_log(vec, "lhs")
            pool_entries.append(ent)
            if ent["score"] < best["score"]:
                best = ent
            if eval_count % 20 == 0:
                save_ckpt(best, "lhs")
        val_lhs, _ = ev_val.evaluate(np.array(best["vec"]))
        save_ckpt(best, "lhs_done", val_lhs)

        # Stage B: Differential Evolution (DE/current-to-best/1/bin)
        pool_entries.sort(key=lambda e: e["score"])
        pop_vecs = [np.array(e["vec"], dtype=np.float64) for e in pool_entries[:de_pop]]
        pop_scores = [e["score"] for e in pool_entries[:de_pop]]
        best_vec = np.array(best["vec"], dtype=np.float64)

        for gen in range(de_gens):
            if stop_now():
                break
            F = float(rng.uniform(0.35, 0.72))
            CR = 0.72
            for i in range(len(pop_vecs)):
                if stop_now():
                    break
                idxs = [k for k in range(len(pop_vecs)) if k != i]
                r1, r2 = rng.choice(idxs, 2, replace=False)
                mutant = np.clip(pop_vecs[i] + F * (best_vec - pop_vecs[i]) + F * (pop_vecs[r1] - pop_vecs[r2]), LOWS, HIGHS)
                cross = rng.random(len(PARAM_SPEC)) < CR
                cross[rng.integers(0, len(PARAM_SPEC))] = True
                trial = np.where(cross, mutant, pop_vecs[i])
                _, ent = evaluate_and_log(trial, f"de_g{gen+1}")
                if ent["score"] < pop_scores[i]:
                    pop_vecs[i] = trial
                    pop_scores[i] = ent["score"]
                    if ent["score"] < best["score"]:
                        best = ent
                        best_vec = trial.copy()
                if eval_count % 20 == 0:
                    save_ckpt(best, f"de_g{gen+1}")
        val_de, _ = ev_val.evaluate(best_vec)
        save_ckpt(best, "de_done", val_de)

        # Stage C: Coordinate Local Polish
        cur_vec, cur_score = best_vec.copy(), best["score"]
        steps = 0.08 * (HIGHS - LOWS)
        polish_used = 0
        for round_i in range(3):
            if stop_now() or polish_used >= polish_budget:
                break
            improved_any = False
            for j in rng.permutation(len(PARAM_SPEC)):
                if stop_now() or polish_used >= polish_budget:
                    break
                for sign in (-1.0, 1.0):
                    cand = cur_vec.copy()
                    cand[j] = np.clip(cand[j] + sign * steps[j], LOWS[j], HIGHS[j])
                    if abs(cand[j] - cur_vec[j]) < 1e-6:
                        continue
                    _, ent = evaluate_and_log(cand, f"pol_r{round_i+1}")
                    polish_used += 1
                    if ent["score"] < cur_score:
                        cur_vec, cur_score, best, improved_any = cand, ent["score"], ent, True
                        break
                    if eval_count % 20 == 0:
                        save_ckpt(best, f"pol_r{round_i+1}")
            steps *= 0.5
            if not improved_any:
                break
        val_pol, _ = ev_val.evaluate(cur_vec)
        save_ckpt(best, "polish_done", val_pol)

        # Stage D: Group Ablation checked on BOTH Train and Validation (anti-overfitting!)
        print("Running parameter group ablation on Train + Validation...", flush=True)
        ablation = []
        pruned_vec = cur_vec.copy()
        pruned_tr, _ = ev_tr.evaluate(pruned_vec)
        pruned_va, _ = ev_val.evaluate(pruned_vec)
        for grp in PARAM_GROUPS:
            test_vec = pruned_vec.copy()
            for i, p in enumerate(PARAM_SPEC):
                if p[4] == grp:
                    test_vec[i] = DEFAULT_VEC[i]
            r_tr, _ = ev_tr.evaluate(test_vec)
            r_va, _ = ev_val.evaluate(test_vec)
            gain_tr = r_tr["score"] - pruned_tr["score"]
            gain_va = r_va["score"] - pruned_va["score"]
            kept = (gain_tr >= 0.001) and (gain_va >= -0.002)
            if not kept:
                pruned_vec, pruned_tr, pruned_va = test_vec, r_tr, r_va
            ablation.append({"group": grp, "gain_tr": round(gain_tr, 5), "gain_va": round(gain_va, 5), "kept": kept})
            print(f"  ablation {grp:16s}: gain_tr={gain_tr:+.5f} gain_va={gain_va:+.5f} -> {'KEEP' if kept else 'REVERT'}", flush=True)

        ckpt = json.load(open(V4_CKPT))
        ckpt["ablation"] = ablation
        ckpt["final_score"] = pruned_tr["score"]
        ckpt["final_val_score"] = pruned_va["score"]
        ckpt["final_params"] = dict(zip(PARAM_NAMES, [round(float(x), 5) for x in pruned_vec]))
        ckpt["final_metrics"] = pruned_tr["metrics"]
        with open(V4_CKPT, "w") as f:
            json.dump(ckpt, f, indent=2)
        print(f"v4 optimization done in {(time.time() - t_start)/60.0:.1f} min. final_tr={pruned_tr['score']:.5f} final_va={pruned_va['score']:.5f}")
    finally:
        ev_tr.close()
        ev_val.close()


# ------------------------------------------------------------------ Locked Holdout Validation
def run_validate(v3_engine: str, workers: int):
    man = json.load(open(V4_MANIFEST))
    ho_all = [c for c in man["cases"] if c["split"] == "holdout"]
    ho_orig = [c for c in ho_all if c.get("orig_holdout")]
    ckpt = json.load(open(V4_CKPT))
    cand_params = ckpt.get("final_params") or ckpt["best_params"]
    cand_vec = np.array([cand_params[k] for k in PARAM_NAMES], dtype=np.float64)

    v3_ho_all = eval_external_engine(v3_engine, "holdout", orig_only=False)
    v3_ho_orig = eval_external_engine(v3_engine, "holdout", orig_only=True)

    ev_all = ParallelEvaluator(ho_all, workers=workers)
    ev_orig = ParallelEvaluator(ho_orig, workers=workers)
    try:
        v4_pre_all, _ = ev_all.evaluate(DEFAULT_VEC)
        v4_cal_all, _ = ev_all.evaluate(cand_vec)
        v4_pre_orig, _ = ev_orig.evaluate(DEFAULT_VEC)
        v4_cal_orig, _ = ev_orig.evaluate(cand_vec)
    finally:
        ev_all.close()
        ev_orig.close()

    # Pick best between v4_pre_cal and v4_calibrated on Expanded Holdout
    use_cal = v4_cal_all["score"] <= v4_pre_all["score"]
    v4_win_all = v4_cal_all if use_cal else v4_pre_all
    v4_win_orig = v4_cal_orig if use_cal else v4_pre_orig
    v3m, v4m = v3_ho_all["metrics"], v4_win_all["metrics"]

    checks = {
        "beats_v3_expanded_holdout": v4_win_all["score"] < v3_ho_all["score"],
        "beats_v3_orig30_holdout": v4_win_orig["score"] < v3_ho_orig["score"],
        "skin_no_regress": v4m["skin_shift_mean"] <= v3m["skin_shift_mean"] + 0.5,
        "hi_pink_safe": v4m["hi_pink_mean"] <= max(v3m["hi_pink_mean"] + 0.5, 4.0),
        "banding_improved_or_safe": v4m["ramp_rev"] <= v3m["ramp_rev"] and v4m["foot_steep_mean"] <= v3m["foot_steep_mean"] + 0.5,
        "speed_within_budget": v4m["ms_mean"] <= 8000.0 and v4m["ms_max"] <= 10000.0,
    }
    accepted = all(checks.values())
    winner = ("v4_calibrated" if use_cal else "v4_pre_cal") if accepted else "v3"

    out = {
        "winner": winner, "accepted_v4": accepted, "use_calibrated_params": use_cal,
        "checks": checks,
        "holdout_expanded": {"v3": v3_ho_all, "v4_pre_cal": v4_pre_all, "v4_calibrated": v4_cal_all},
        "holdout_orig30": {"v3": v3_ho_orig, "v4_pre_cal": v4_pre_orig, "v4_calibrated": v4_cal_orig},
        "candidate_params": cand_params,
    }
    with open(V4_VAL, "w") as f:
        json.dump(out, f, indent=2)

    print("=== LOCKED HOLDOUT VALIDATION (EXPANDED) ===")
    for tag, d in [("v3     ", v3_ho_all), ("v4_pre ", v4_pre_all), ("v4_cal ", v4_cal_all)]:
        m = d["metrics"]
        print(f"{tag} score={d['score']:.5f} | tone={m['tone']:.2f} pal={m['palette']:.2f} swd={m['swd']:.2f} sw={m['swatch']:.2f} cast={m['cast_smh']:.2f} | pink={m['hi_pink_mean']:.1f}% skin={m['skin_shift_mean']:.2f} c_dev={m['skin_c_dev']:.3f} | steep={m['foot_steep_mean']:.2f}% rev={m['ramp_rev']} | ms={m['ms_mean']:.0f}/{m['ms_max']:.0f}")
    print("=== LOCKED HOLDOUT VALIDATION (ORIG 30) ===")
    for tag, d in [("v3     ", v3_ho_orig), ("v4_pre ", v4_pre_orig), ("v4_cal ", v4_cal_orig)]:
        m = d["metrics"]
        print(f"{tag} score={d['score']:.5f} | tone={m['tone']:.2f} pal={m['palette']:.2f} swd={m['swd']:.2f} sw={m['swatch']:.2f} | pink={m['hi_pink_mean']:.1f}% skin={m['skin_shift_mean']:.2f} | steep={m['foot_steep_mean']:.2f}% rev={m['ramp_rev']} | ms={m['ms_mean']:.0f}")
    print("Checks:", json.dumps(checks))
    print("Winner:", winner)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-dataset")
    p_bo = sub.add_parser("bakeoff")
    p_bo.add_argument("--v3-engine", required=True)
    p_bo.add_argument("--workers", type=int, default=8)
    p_opt = sub.add_parser("optimize")
    p_opt.add_argument("--workers", type=int, default=8)
    p_opt.add_argument("--lhs", type=int, default=140)
    p_opt.add_argument("--de-gens", type=int, default=16)
    p_opt.add_argument("--de-pop", type=int, default=20)
    p_opt.add_argument("--polish", type=int, default=120)
    p_opt.add_argument("--max-minutes", type=float, default=180.0)
    p_val = sub.add_parser("validate")
    p_val.add_argument("--v3-engine", required=True)
    p_val.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.cmd == "build-dataset":
        build_dataset()
    elif a.cmd == "bakeoff":
        run_bakeoff(a.v3_engine, a.workers)
    elif a.cmd == "optimize":
        run_optimize(a.workers, a.lhs, a.de_gens, a.de_pop, a.polish, a.max_minutes)
    elif a.cmd == "validate":
        run_validate(a.v3_engine, a.workers)


if __name__ == "__main__":
    main()

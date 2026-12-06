"""Calibration dataset builder, multi-objective CPU optimizer, ablation & holdout validator for peniruwarna v3.

Usage:
  .venv/bin/python engine/tools/calibrate.py build-synthetic
  .venv/bin/python engine/tools/calibrate.py download-real --target 36
  .venv/bin/python engine/tools/calibrate.py build-manifest
  .venv/bin/python engine/tools/calibrate.py baseline --v2-engine /tmp/pw_v2_engine
  caffeinate -i .venv/bin/python engine/tools/calibrate.py optimize --workers 8 --max-minutes 100
  .venv/bin/python engine/tools/calibrate.py validate --v2-engine /tmp/pw_v2_engine

All generated data lives in <repo>/.calibration_data/ (gitignored) with strict disk guards (< 94% disk, < 100 MB).
Read-only footage folders (Film Color Palette/, Clip Film/, REAL SLOG/) are never modified.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENGINE_DIR = os.path.join(REPO, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from peniruwarna_engine import colorspace as cs  # noqa: E402
from peniruwarna_engine import grade, lut as lutmod, match, reference as ref, skin  # noqa: E402

CAL_DIR = os.path.join(REPO, ".calibration_data")
SYN_DIR = os.path.join(CAL_DIR, "synthetic")
REAL_DIR = os.path.join(CAL_DIR, "real")
AUDIT_DIR = os.path.join(REPO, ".audit")
PALETTE_DIR = os.path.join(REPO, "Film Color Palette")
MANIFEST_PATH = os.path.join(CAL_DIR, "manifest.json")
CHECKPOINT_PATH = os.path.join(CAL_DIR, "checkpoints.json")
BASELINE_PATH = os.path.join(CAL_DIR, "baselines.json")
VALIDATION_PATH = os.path.join(CAL_DIR, "validation.json")

UA = {"User-Agent": "PeniruwarnaCalibration/1.0 (local color calibration research; contact: local@example.org)"}
DISK_STOP_PCT = 94.0
CAL_MAX_MB = 85.0
METRIC_SIDE = 360


# ------------------------------------------------------------------ disk & IO guards
def disk_used_pct(path=REPO) -> float:
    u = shutil.disk_usage(path)
    return 100.0 * (u.used / u.total)


def dir_size_mb(path) -> float:
    if not os.path.exists(path):
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            p = os.path.join(root, fn)
            if os.path.isfile(p):
                total += os.path.getsize(p)
    return total / (1024.0 * 1024.0)


def check_disk_guard(label=""):
    pct = disk_used_pct()
    mb = dir_size_mb(CAL_DIR)
    if pct >= DISK_STOP_PCT:
        raise RuntimeError(f"Disk guard triggered ({pct:.1f}% >= {DISK_STOP_PCT}%) during {label}")
    if mb >= CAL_MAX_MB:
        raise RuntimeError(f"Calibration data cap triggered ({mb:.1f} MB >= {CAL_MAX_MB} MB) during {label}")


def save_rgb(path, rgb, quality=92):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bgr = (np.clip(rgb[..., ::-1], 0, 1) * 255.0 + 0.5).astype(np.uint8)
    if path.lower().endswith((".jpg", ".jpeg")):
        cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(path, bgr)


# ------------------------------------------------------------------ Part A: Synthetic Ground-Truth Suite
# Macbeth ColorChecker 24 standard sRGB patches (0..1)
COLORCHECKER_SRGB = np.array([
    [0.451, 0.322, 0.267], [0.761, 0.588, 0.510], [0.384, 0.478, 0.616], [0.341, 0.424, 0.263],
    [0.522, 0.502, 0.694], [0.404, 0.741, 0.667], [0.839, 0.494, 0.173], [0.314, 0.357, 0.651],
    [0.757, 0.353, 0.388], [0.369, 0.235, 0.424], [0.616, 0.737, 0.251], [0.878, 0.639, 0.180],
    [0.220, 0.239, 0.588], [0.275, 0.580, 0.286], [0.686, 0.212, 0.235], [0.906, 0.780, 0.122],
    [0.733, 0.337, 0.584], [0.031, 0.522, 0.631], [0.953, 0.953, 0.949], [0.784, 0.784, 0.784],
    [0.627, 0.627, 0.627], [0.478, 0.478, 0.475], [0.333, 0.333, 0.333], [0.204, 0.204, 0.204],
], dtype=np.float64)

# Fitzpatrick I..VI skin centers in OKLab (L, a, b)
FITZPATRICK = {
    "fitz1": (0.78, 0.036, 0.030),   # Very fair (train)
    "fitz2": (0.71, 0.044, 0.044),   # Fair (holdout)
    "fitz3": (0.63, 0.048, 0.058),   # Medium / olive (train)
    "fitz4": (0.55, 0.052, 0.062),   # Tan / sawo matang (holdout)
    "fitz5": (0.44, 0.048, 0.052),   # Brown (train)
    "fitz6": (0.33, 0.034, 0.032),   # Deep dark (holdout)
}

LIGHT_CASTS = {
    "neutral": (0.000, 0.000),
    "tungsten": (0.022, 0.048),
    "fluorescent": (-0.036, 0.026),
    "magenta": (0.044, -0.020),
    "cyan": (-0.036, -0.024),
}


def apply_known_filmic_grade(rgb, style: str) -> np.ndarray:
    """Analytical filmic looks in OKLab used as exact synthetic ground-truth grades."""
    lab = cs.display709_to_oklab(np.clip(rgb, 0, 1).reshape(-1, 3))
    L, a, b = lab[:, 0].copy(), lab[:, 1].copy(), lab[:, 2].copy()
    if style == "teal_orange":
        # S-curve contrast + teal shadows + warm orange mids + clean cream highlights
        L2 = np.clip(0.06 + 0.90 * (0.5 + 0.5 * np.tanh((L - 0.5) * 2.2) / np.tanh(1.1)), 0, 1)
        sh = np.clip((0.55 - L) / 0.45, 0, 1) ** 1.5
        hi = np.clip((L - 0.65) / 0.35, 0, 1) ** 1.5
        a2 = a * 1.08 - 0.030 * sh + 0.004 * hi
        b2 = b * 1.12 - 0.024 * sh + 0.012 * hi
        # Warm foliage slightly toward olive-gold, cool blues toward cyan-teal
        green_w = np.clip(-a / 0.08, 0, 1) * np.clip(b / 0.08, 0, 1)
        a2 -= 0.012 * green_w
        b2 -= 0.032 * green_w
    elif style == "kodak_warm":
        # Classic Kodak 2383 warm golden mids, deep clean blacks, subtle cyan shadow floor
        L2 = np.clip(0.04 + 0.94 * (L ** 1.06), 0, 1)
        mid = np.exp(-0.5 * ((L - 0.52) / 0.24) ** 2)
        sh = np.clip((0.35 - L) / 0.35, 0, 1) ** 1.5
        a2 = a * 1.05 + 0.014 * mid - 0.012 * sh
        b2 = b * 1.15 + 0.032 * mid - 0.010 * sh
    elif style == "bleach_cool":
        # High contrast, desaturated, cool steel midtones/shadows, neutral highlights
        L2 = np.clip(0.02 + 0.97 * (0.5 + 0.5 * np.tanh((L - 0.48) * 2.7) / np.tanh(1.35)), 0, 1)
        sh = np.clip((0.60 - L) / 0.55, 0, 1)
        a2 = a * 0.68 - 0.010 * sh
        b2 = b * 0.68 - 0.022 * sh
    elif style == "pastel_film":
        # Lifted milky blacks, soft highlights, gentle warm pastel chroma
        L2 = np.clip(0.14 + 0.78 * L, 0, 1)
        a2 = a * 0.85 + 0.008 * (1.0 - np.clip((L - 0.75) / 0.25, 0, 1))
        b2 = b * 0.92 + 0.018 * (1.0 - np.clip((L - 0.80) / 0.20, 0, 1))
    else:
        raise ValueError(style)
    out = np.column_stack([L2, a2, b2])
    return np.clip(cs.oklab_to_display709(out), 0, 1).reshape(rgb.shape)


def _make_colorchecker(h=240, w=360) -> np.ndarray:
    rng = np.random.default_rng(101)
    img = np.full((h, w, 3), 0.16, dtype=np.float64)
    # Smooth grey ramp at top + sky-like bright strip
    img[6:28, 12:w - 12] = np.linspace(0.05, 0.97, w - 24)[None, :, None]
    # 4 x 6 ColorChecker patches with subtle natural micro-texture
    pad_x, pad_y = 18, 38
    cw = (w - 2 * pad_x) // 6
    ch = (h - pad_y - 16) // 4
    for r in range(4):
        for c in range(6):
            rgb = COLORCHECKER_SRGB[r * 6 + c]
            y0, y1 = pad_y + r * ch + 4, pad_y + (r + 1) * ch - 4
            x0, x1 = pad_x + c * cw + 4, pad_x + (c + 1) * cw - 4
            img[y0:y1, x0:x1] = np.clip(rgb + rng.normal(0, 0.004, (y1 - y0, x1 - x0, 3)), 0, 1)
    return img


def _make_gradient_suite(h=240, w=360) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.float64)
    x = np.linspace(0.02, 0.98, w)
    bands = [
        (1.0, 1.0, 1.0),    # neutral grey ramp
        (1.0, 0.35, 0.25),  # red-orange
        (0.95, 0.85, 0.25), # yellow
        (0.25, 0.85, 0.35), # green
        (0.25, 0.85, 0.90), # cyan
        (0.30, 0.45, 0.95), # blue
        (0.85, 0.35, 0.85), # magenta
        (0.85, 0.65, 0.55), # skin-like ramp
    ]
    bh = h // len(bands)
    for i, col in enumerate(bands):
        y0, y1 = i * bh, (i + 1) * bh if i < len(bands) - 1 else h
        t = np.linspace(0.0, 1.0, y1 - y0)[:, None]
        base = x[None, :, None] * np.array(col)[None, None, :]
        # Mix vertical saturation gradient with horizontal luma ramp
        grey = x[None, :, None] * np.ones((1, 1, 3))
        img[y0:y1] = np.clip((1 - 0.55 * t[:, :, None]) * base + 0.55 * t[:, :, None] * grey, 0, 1)
    return img


def _make_fitz_room(fitz_id: str, cast_id: str, seed: int, h=240, w=320):
    """Synthetic portrait with exact skin mask, tinted room walls, bright ceiling strip, and coloured props."""
    rng = np.random.default_rng(seed)
    skin_L, skin_a, skin_b = FITZPATRICK[fitz_id]
    cast_a, cast_b = LIGHT_CASTS[cast_id]

    lab = np.zeros((h, w, 3), dtype=np.float64)
    # Wall gradient with ambient room light cast
    yy, xx = np.mgrid[0:h, 0:w]
    wall_L = 0.24 + 0.52 * (1.0 - yy / h) + 0.08 * np.sin(xx / w * np.pi)
    lab[..., 0] = np.clip(wall_L + rng.normal(0, 0.012, (h, w)), 0.14, 0.85)
    lab[..., 1] = cast_a + rng.normal(0, 0.004, (h, w))
    lab[..., 2] = cast_b + rng.normal(0, 0.004, (h, w))

    # Bright white ceiling/wall strip carrying the ambient cast
    lab[:36, :, 0] = np.clip(0.80 + 0.10 * (1.0 - yy[:36] / 36.0) + rng.normal(0, 0.006, (36, w)), 0.75, 0.93)
    lab[:36, :, 1] = cast_a + rng.normal(0, 0.003, (36, w))
    lab[:36, :, 2] = cast_b + rng.normal(0, 0.003, (36, w))

    # Two coloured background props (foliage plant left, blue/teal frame right)
    plant = (yy > 110) & (xx < 65)
    lab[plant, 0] = rng.uniform(0.32, 0.58, plant.sum())
    lab[plant, 1] = -0.075 + cast_a * 0.5 + rng.normal(0, 0.008, plant.sum())
    lab[plant, 2] = 0.075 + cast_b * 0.5 + rng.normal(0, 0.008, plant.sum())
    prop = (yy > 90) & (xx > w - 65)
    lab[prop, 0] = rng.uniform(0.30, 0.62, prop.sum())
    lab[prop, 1] = -0.030 + cast_a * 0.5 + rng.normal(0, 0.008, prop.sum())
    lab[prop, 2] = -0.075 + cast_b * 0.5 + rng.normal(0, 0.008, prop.sum())

    # Realistic 3D-shaded oval portrait head/neck with specular forehead highlight + soft shadow side
    cy, cx = h * 0.54, w * 0.50
    ry, rx = h * 0.28, w * 0.17
    ell = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    neck = (yy >= cy + ry * 0.65) & (yy < h - 18) & (np.abs(xx - cx) < rx * 0.52)
    smask = ell | neck
    # Directional shading across face
    shade = 1.0 - 0.14 * ((xx - cx) / rx) - 0.10 * ((yy - cy) / ry)
    lab[smask, 0] = np.clip(skin_L * shade[smask] + rng.normal(0, 0.012, smask.sum()), 0.18, 0.88)
    # Ambient cast leaks softly (~25%) onto skin while skin stays near its Fitzpatrick locus
    lab[smask, 1] = skin_a + 0.20 * cast_a + rng.normal(0, 0.005, smask.sum())
    lab[smask, 2] = skin_b + 0.20 * cast_b + rng.normal(0, 0.005, smask.sum())

    src_rgb = np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)

    # Ground-truth neutral-balanced room (same scene with cast=0, preserving skin)
    gt_lab = lab.copy()
    gt_lab[~smask, 1] -= cast_a
    gt_lab[~smask, 2] -= cast_b
    gt_lab[plant, 1] = lab[plant, 1] - cast_a * 0.5
    gt_lab[plant, 2] = lab[plant, 2] - cast_b * 0.5
    gt_lab[prop, 1] = lab[prop, 1] - cast_a * 0.5
    gt_lab[prop, 2] = lab[prop, 2] - cast_b * 0.5
    gt_neutral_rgb = np.clip(cs.oklab_to_display709(gt_lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)
    return src_rgb, gt_neutral_rgb, smask


def _make_log_scene(log_id: str, gamut_id: str, style: str, seed: int, h=240, w=360):
    """Scene-linear HDR scene -> camera log PNG + exact CST Rec.709 + exact graded ground-truth."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    lin709 = np.zeros((h, w, 3), dtype=np.float64)
    # Bright sky top (+2.2 stops over 0.18 mid-grey, linear ~0.85..2.2)
    sky = yy < 62
    sky_grad = 1.6 - 0.7 * (yy[sky] / 62.0)
    lin709[sky, 0] = sky_grad * 0.92
    lin709[sky, 1] = sky_grad * 0.97
    lin709[sky, 2] = sky_grad * 1.05
    # Foliage / ground midtones
    mid = (yy >= 62) & (yy < 165)
    lin709[mid, 0] = rng.uniform(0.08, 0.22, mid.sum())
    lin709[mid, 1] = rng.uniform(0.16, 0.36, mid.sum())
    lin709[mid, 2] = rng.uniform(0.05, 0.14, mid.sum())
    # Foreground warm rock / earth + dark shadow region
    fg = yy >= 165
    lin709[fg, 0] = rng.uniform(0.04, 0.28, fg.sum())
    lin709[fg, 1] = rng.uniform(0.03, 0.19, fg.sum())
    lin709[fg, 2] = rng.uniform(0.02, 0.12, fg.sum())
    # Add a neutral grey building & warm terracotta wall on left/right
    bldg = (yy >= 62) & (yy < 165) & (xx < 110)
    gval = rng.uniform(0.10, 0.45, bldg.sum())
    lin709[bldg] = gval[:, None] * np.array([1.0, 1.0, 1.01])
    terra = (yy >= 75) & (yy < 165) & (xx > 250)
    lin709[terra, 0] = rng.uniform(0.25, 0.48, terra.sum())
    lin709[terra, 1] = rng.uniform(0.12, 0.24, terra.sum())
    lin709[terra, 2] = rng.uniform(0.06, 0.12, terra.sum())

    # Convert scene-linear Rec.709 -> camera gamut -> camera Log code values
    lin_cam = np.maximum(lin709 @ cs.gamut_matrix("rec709", gamut_id).T, 0.0)
    log_code = np.clip(cs.LOG_CURVES[log_id].encode(lin_cam), 0.0, 1.0)

    # Reference & ground truth: CST Rec.709 display -> known filmic grade
    disp_gt = cs.cst_to_rec709(log_code, log_id, gamut_id)
    graded_gt = apply_known_filmic_grade(disp_gt, style)
    return log_code, graded_gt


def build_synthetic():
    check_disk_guard("build-synthetic")
    os.makedirs(SYN_DIR, exist_ok=True)
    meta = []

    # 1. ColorChecker 24-patch x 4 styles (2 train, 2 holdout)
    cc = _make_colorchecker()
    cc_src = os.path.join(SYN_DIR, "colorchecker_src.png")
    save_rgb(cc_src, cc)
    for style, split in [("teal_orange", "train"), ("kodak_warm", "train"),
                         ("bleach_cool", "holdout"), ("pastel_film", "holdout")]:
        gt = apply_known_filmic_grade(cc, style)
        ref_p = os.path.join(SYN_DIR, f"colorchecker_{style}_ref.png")
        save_rgb(ref_p, gt)
        meta.append({
            "id": f"syn_cc_{style}", "pool": "synthetic_gt", "split": split,
            "source": cc_src, "log": "rec709", "gamut": "rec709",
            "reference": ref_p, "gt": ref_p, "has_room_cast": False,
        })

    # 2. Smooth Anti-Banding Gradients (1 train, 1 holdout)
    grad = _make_gradient_suite()
    grad_src = os.path.join(SYN_DIR, "gradient_src.png")
    save_rgb(grad_src, grad)
    for style, split in [("teal_orange", "train"), ("bleach_cool", "holdout")]:
        gt = apply_known_filmic_grade(grad, style)
        ref_p = os.path.join(SYN_DIR, f"gradient_{style}_ref.png")
        save_rgb(ref_p, gt)
        meta.append({
            "id": f"syn_grad_{style}", "pool": "synthetic_grad", "split": split,
            "source": grad_src, "log": "rec709", "gamut": "rec709",
            "reference": ref_p, "gt": ref_p, "has_room_cast": False,
        })

    # 3. Fitzpatrick I..VI under 5 casts (train: fitz1/3/5, holdout: fitz2/4/6)
    fitz_cases = [
        # (fitz, cast, style, split)
        ("fitz1", "magenta", "teal_orange", "train"),
        ("fitz1", "tungsten", "kodak_warm", "train"),
        ("fitz3", "fluorescent", "teal_orange", "train"),
        ("fitz3", "cyan", "kodak_warm", "train"),
        ("fitz5", "magenta", "bleach_cool", "train"),
        ("fitz5", "neutral", "pastel_film", "train"),
        ("fitz2", "magenta", "teal_orange", "holdout"),
        ("fitz2", "fluorescent", "pastel_film", "holdout"),
        ("fitz4", "tungsten", "teal_orange", "holdout"),
        ("fitz4", "cyan", "bleach_cool", "holdout"),
        ("fitz6", "magenta", "kodak_warm", "holdout"),
        ("fitz6", "neutral", "teal_orange", "holdout"),
    ]
    for i, (fid, cid, style, split) in enumerate(fitz_cases):
        src_rgb, gt_neu, smask = _make_fitz_room(fid, cid, seed=200 + i)
        ref_rgb = apply_known_filmic_grade(gt_neu, style)
        src_p = os.path.join(SYN_DIR, f"{fid}_{cid}_src.png")
        ref_p = os.path.join(SYN_DIR, f"{fid}_{cid}_{style}_ref.png")
        mask_p = os.path.join(SYN_DIR, f"{fid}_{cid}_mask.png")
        save_rgb(src_p, src_rgb)
        save_rgb(ref_p, ref_rgb)
        cv2.imwrite(mask_p, (smask.astype(np.uint8) * 255))
        meta.append({
            "id": f"syn_{fid}_{cid}_{style}", "pool": "synthetic_skin", "split": split,
            "source": src_p, "log": "rec709", "gamut": "rec709",
            "reference": ref_p, "gt": ref_p, "skin_mask": mask_p,
            "has_room_cast": cid != "neutral", "cast_id": cid, "fitz": fid,
        })

    # 4. 5 Camera Log Curves (train: slog3, vlog, clog3; holdout: applelog, arri_logc4)
    log_cases = [
        ("slog3", "sgamut3cine", "teal_orange", "train"),
        ("vlog", "vgamut", "kodak_warm", "train"),
        ("clog3", "cinemagamut", "bleach_cool", "train"),
        ("applelog", "rec2020", "teal_orange", "holdout"),
        ("arri_logc4", "awg4", "kodak_warm", "holdout"),
    ]
    for i, (log_id, gamut_id, style, split) in enumerate(log_cases):
        log_img, gt_img = _make_log_scene(log_id, gamut_id, style, seed=300 + i)
        src_p = os.path.join(SYN_DIR, f"log_{log_id}_src.png")
        ref_p = os.path.join(SYN_DIR, f"log_{log_id}_{style}_ref.png")
        save_rgb(src_p, log_img)
        save_rgb(ref_p, gt_img)
        meta.append({
            "id": f"syn_log_{log_id}_{style}", "pool": "synthetic_log", "split": split,
            "source": src_p, "log": log_id, "gamut": gamut_id,
            "reference": ref_p, "gt": ref_p, "has_room_cast": False,
        })

    with open(os.path.join(SYN_DIR, "synthetic_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Synthetic suite built: {len(meta)} cases ({dir_size_mb(SYN_DIR):.2f} MB)")


# ------------------------------------------------------------------ Part B: Polite Wikimedia Downloader
ALLOWED_LICENSES = ("cc0", "public domain", "pd", "cc by", "cc-by")

WIKI_QUERIES = [
    # (category, search_query, target_count, require_face)
    ("portrait_diverse", "incategory:Featured_pictures_of_people filetype:bitmap", 8, True),
    ("portrait_dark_tan", "portrait Africa woman OR man filetype:bitmap", 6, True),
    ("portrait_indoor", "portrait studio face photo filetype:bitmap", 6, True),
    ("outdoor_sky", "landscape blue sky clouds trees daylight filetype:bitmap", 6, False),
    ("night_neon", "night street neon city lights urban filetype:bitmap", 5, False),
    ("film_ref", "incategory:Featured_pictures_of_landscapes filetype:bitmap", 7, False),
]


def _wiki_json(params: dict) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _license_ok(lic: str) -> bool:
    low = (lic or "").lower()
    if not low or "fair use" in low or "copyright" in low or "nc" in low:
        return False
    return any(tok in low for tok in ALLOWED_LICENSES)


def _clean_html(text: str) -> str:
    import re
    return re.sub(r"<[^>]+>", "", text or "").strip().replace("\n", " ")[:120]


def download_real(target_total=36):
    check_disk_guard("download-real start")
    os.makedirs(REAL_DIR, exist_ok=True)
    meta_path = os.path.join(REAL_DIR, "real_meta.json")
    records = json.load(open(meta_path)) if os.path.isfile(meta_path) else []
    seen_titles = {r["title"] for r in records}
    cat_counts: dict[str, int] = {}
    for r in records:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    for cat, query, want, req_face in WIKI_QUERIES:
        if len(records) >= target_total:
            break
        got = cat_counts.get(cat, 0)
        if got >= want:
            continue
        try:
            check_disk_guard(f"query {cat}")
            data = _wiki_json({
                "action": "query", "generator": "search", "gsrnamespace": "6",
                "gsrsearch": query, "gsrlimit": "32",
                "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": "1024", "format": "json",
            })
        except Exception as e:
            print(f"[wiki] query '{cat}' failed: {e}")
            time.sleep(1.0)
            continue

        pages = list((data.get("query") or {}).get("pages", {}).values())
        for p in pages:
            if got >= want or len(records) >= target_total:
                break
            title = p.get("title", "")
            if title in seen_titles or not title:
                continue
            ii_list = p.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = ii.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            w0, h0 = ii.get("width", 0), ii.get("height", 0)
            if min(w0, h0) < 360:
                continue
            em = ii.get("extmetadata") or {}
            lic = (em.get("LicenseShortName") or {}).get("value", "")
            if not _license_ok(lic):
                continue
            author = _clean_html((em.get("Artist") or {}).get("value", "Unknown"))
            img_url = ii.get("thumburl") or ii.get("url")
            desc_url = ii.get("descriptionurl") or img_url
            if not img_url:
                continue

            time.sleep(0.75)  # Polite pacing (0.5-1.0s) to avoid 429 rate-limit
            try:
                check_disk_guard(f"dl {title}")
                raw = urllib.request.urlopen(urllib.request.Request(img_url, headers=UA), timeout=20).read()
            except urllib.error.HTTPError as e:
                print(f"[wiki] HTTP {e.code} on {title}, skipping")
                if e.code == 429:
                    time.sleep(2.5)
                    break  # Move to next query politely instead of hammering
                continue
            except Exception as e:
                print(f"[wiki] err on {title}: {e}")
                continue

            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None or min(bgr.shape[:2]) < 300:
                continue
            # Skip grayscale / near-monochrome images (e.g. old B&W scans)
            rgb = bgr[..., ::-1].astype(np.float64) / 255.0
            sat = float(np.std(rgb - rgb.mean(axis=-1, keepdims=True)))
            if sat < 0.025:
                continue
            # Resize to max 1024px to keep disk footprint tiny
            H, W = rgb.shape[:2]
            if max(H, W) > 1024:
                s = 1024.0 / max(H, W)
                bgr = cv2.resize(bgr, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
                rgb = bgr[..., ::-1].astype(np.float64) / 255.0

            faces = skin.detect_faces(rgb)
            if req_face and len(faces) == 0:
                continue

            fname = f"{cat}_{got + 1:02d}.jpg"
            out_p = os.path.join(REAL_DIR, fname)
            cv2.imwrite(out_p, bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
            seen_titles.add(title)
            got += 1
            cat_counts[cat] = got
            records.append({
                "file": fname, "path": out_p, "category": cat, "title": title,
                "url": desc_url, "author": author, "license": lic,
                "width": bgr.shape[1], "height": bgr.shape[0], "faces": len(faces),
            })
            print(f"[wiki] saved {fname} ({bgr.shape[1]}x{bgr.shape[0]}, faces={len(faces)}, {lic})")

    with open(os.path.join(REAL_DIR, "real_meta.json"), "w") as f:
        json.dump(records, f, indent=2)

    # Document every source & license in .calibration_data/SOURCES.md
    lines = [
        "# Calibration Real-World Open Dataset Sources",
        "",
        f"Total images downloaded: {len(records)} ({dir_size_mb(REAL_DIR):.2f} MB).",
        "All files retrieved from Wikimedia Commons API with open licenses (CC0 / Public Domain / CC-BY).",
        "",
        "| File | Category | Size | Faces | License | Author | Source |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['file']} | {r['category']} | {r['width']}x{r['height']} | {r['faces']} | "
            f"{r['license']} | {r['author']} | {r['url']} |"
        )
    with open(os.path.join(CAL_DIR, "SOURCES.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Real dataset ready: {len(records)} images ({dir_size_mb(REAL_DIR):.2f} MB), disk={disk_used_pct():.1f}%")


# ------------------------------------------------------------------ Part C: Train vs Holdout Manifest
def build_manifest():
    cases = []

    # 1. Local real footage pairs (21 cases: 4 train refs -> 12 train, 3 holdout refs -> 9 holdout)
    local_frames = [
        ("clip1", os.path.join(AUDIT_DIR, "frames", "clip1.png"), "rec709", "rec709"),
        ("clip4", os.path.join(AUDIT_DIR, "frames", "clip4.png"), "rec709", "rec709"),
        ("slog3", os.path.join(AUDIT_DIR, "frames", "slog3.png"), "slog3", "sgamut3cine"),
    ]
    train_refs = {"images.jpeg", "images (2).jpeg", "images (4).jpeg", "images (6).jpeg"}
    holdout_refs = {"images (1).jpeg", "images (3).jpeg", "images (5).jpeg"}
    if os.path.isdir(PALETTE_DIR):
        for cid, fpath, log_id, gamut_id in local_frames:
            if not os.path.isfile(fpath):
                continue
            for rname in sorted(os.listdir(PALETTE_DIR)):
                if not rname.lower().endswith(ref.SUPPORTED_EXT):
                    continue
                split = "train" if rname in train_refs else "holdout"
                rid = os.path.splitext(rname)[0].replace(" ", "").replace("(", "_").replace(")", "")
                cases.append({
                    "id": f"local_{cid}__{rid}", "pool": "local_real", "split": split,
                    "source": fpath, "log": log_id, "gamut": gamut_id,
                    "reference": os.path.join(PALETTE_DIR, rname),
                    "has_room_cast": cid == "clip4",
                })

    # 2. Synthetic ground-truth suite
    syn_meta_p = os.path.join(SYN_DIR, "synthetic_meta.json")
    if os.path.isfile(syn_meta_p):
        cases.extend(json.load(open(syn_meta_p)))

    # 3. Real-world Wikimedia images (strictly split source AND reference sets 60% train / 40% holdout)
    real_meta_p = os.path.join(REAL_DIR, "real_meta.json")
    if os.path.isfile(real_meta_p):
        raw_real = json.load(open(real_meta_p))
        # Filter out monochromatic / sepia vintage scans using OKLab a/b minor eigenvalue >= 0.006
        real_items = []
        for r in raw_real:
            if not os.path.isfile(r["path"]):
                continue
            rgb_chk = cv2.imread(r["path"])[::4, ::4, ::-1].astype(np.float64) / 255.0
            lab_chk = cs.display709_to_oklab(rgb_chk.reshape(-1, 3))
            eig_min = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(lab_chk[:, 1:].T))[0], 0.0)))
            if eig_min >= 0.006:
                real_items.append(r)
        src_items = [r for r in real_items if r["category"] != "film_ref"]
        ref_items = [r for r in real_items if r["category"] == "film_ref"]
        # Fallback if few film_ref images downloaded: use local palette cards strictly split by train/holdout
        local_train_ref_paths = [os.path.join(PALETTE_DIR, n) for n in sorted(train_refs) if os.path.isfile(os.path.join(PALETTE_DIR, n))]
        local_hold_ref_paths = [os.path.join(PALETTE_DIR, n) for n in sorted(holdout_refs) if os.path.isfile(os.path.join(PALETTE_DIR, n))]

        # Deterministic stratified 60/40 split per category
        by_cat: dict[str, list] = {}
        for r in src_items:
            by_cat.setdefault(r["category"], []).append(r)
        train_srcs, hold_srcs = [], []
        for cat, items in sorted(by_cat.items()):
            cut = max(1, int(round(len(items) * 0.6)))
            train_srcs.extend(items[:cut])
            hold_srcs.extend(items[cut:])

        cut_r = max(1, int(round(len(ref_items) * 0.6))) if ref_items else 0
        train_wiki_refs = [r["path"] for r in ref_items[:cut_r]] + local_train_ref_paths
        hold_wiki_refs = [r["path"] for r in ref_items[cut_r:]] + local_hold_ref_paths

        for idx, s in enumerate(train_srcs):
            rp = train_wiki_refs[idx % len(train_wiki_refs)]
            cases.append({
                "id": f"wiki_tr_{os.path.splitext(s['file'])[0]}", "pool": "wiki_real", "split": "train",
                "source": s["path"], "log": "rec709", "gamut": "rec709", "reference": rp,
                "category": s["category"], "has_room_cast": False,
            })
        for idx, s in enumerate(hold_srcs):
            rp = hold_wiki_refs[idx % len(hold_wiki_refs)]
            cases.append({
                "id": f"wiki_ho_{os.path.splitext(s['file'])[0]}", "pool": "wiki_real", "split": "holdout",
                "source": s["path"], "log": "rec709", "gamut": "rec709", "reference": rp,
                "category": s["category"], "has_room_cast": False,
            })

    n_tr = sum(1 for c in cases if c["split"] == "train")
    n_ho = sum(1 for c in cases if c["split"] == "holdout")
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "train_count": n_tr, "holdout_count": n_ho, "cases": cases}
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest saved: {len(cases)} total cases (train={n_tr}, holdout={n_ho}, holdout_pct={100*n_ho/max(len(cases),1):.1f}%)")


# ------------------------------------------------------------------ Parameter Space (Visually Realistic Bounds)
# Each entry: (name, low, high, fase1_default, group)
PARAM_SPEC = [
    # Group 1: Tone & Base Banding
    ("TONE_WEIGHT",           0.72, 0.96, 0.85, "tone_ot"),
    ("BAND_WIDTH",            0.14, 0.28, 0.20, "tone_ot"),
    # Group 2: Residual Sliced-OT (hue-specific transfer)
    ("OT_AMOUNT",             0.55, 1.00, 0.85, "tone_ot"),
    ("OT_L_SHARE",            0.20, 0.80, 0.50, "tone_ot"),
    ("OT_MAX_AB",             0.07, 0.16, 0.12, "tone_ot"),
    ("OT_CHROMA_GAIN",        0.55, 1.25, 0.90, "tone_ot"),
    ("GRID_SIGMA",            0.90, 1.80, 1.20, "tone_ot"),
    ("CONF_K",                3.00, 11.0, 6.00, "tone_ot"),
    # Group 3: Split-Toning & Neutral Tints
    ("NEUTRAL_TINT_SHADOW",   0.015, 0.050, 0.035, "neutral_split"),
    ("NEUTRAL_TINT_MID",      0.012, 0.042, 0.030, "neutral_split"),
    ("HL_TINT_MAX",           0.006, 0.016, 0.012, "neutral_split"),
    # Group 4: Palette Card Swatch Anchors
    ("ANCHOR_AMOUNT",         0.25, 0.85, 0.50, "swatch"),
    ("ANCHOR_RADIUS",         0.08, 0.18, 0.12, "swatch"),
    # Group 5: Skin Protection & Gamut Anti-Banding
    ("SKIN_GRID_SIGMA",       1.05, 2.20, 1.50, "skin_gamut"),
    ("PROTECT_AMOUNT",        0.88, 0.98, 0.95, "skin_gamut"),
    ("SKIN_WB_MAX_DEG",       2.00, 4.00, 3.00, "skin_gamut"),
    ("GAMUT_SOFT",            0.72, 0.88, 0.80, "skin_gamut"),
    # Group 6: Selective Neutral Cast Removal & Specular Roll-off
    ("NEUTRAL_CAST_STRENGTH", 0.45, 0.95, 0.75, "selective_neutral"),
    ("HL_CAST_CLEAN",         0.50, 0.92, 0.75, "selective_neutral"),
    ("HL_SPEC_ROLLOFF",       0.70, 0.96, 0.92, "selective_neutral"),
]

PARAM_NAMES = [p[0] for p in PARAM_SPEC]
LOWS = np.array([p[1] for p in PARAM_SPEC], dtype=np.float64)
HIGHS = np.array([p[2] for p in PARAM_SPEC], dtype=np.float64)
FASE1_VEC = np.array([p[3] for p in PARAM_SPEC], dtype=np.float64)
PARAM_GROUPS = sorted(set(p[4] for p in PARAM_SPEC))


def apply_params(vec: np.ndarray, match_mod=match):
    vals = dict(zip(PARAM_NAMES, vec))
    match_mod.TONE_WEIGHT = float(vals["TONE_WEIGHT"])
    match_mod.BAND_WIDTH = float(vals["BAND_WIDTH"])
    match_mod.OT_AMOUNT = float(vals["OT_AMOUNT"])
    match_mod.OT_L_SHARE = float(vals["OT_L_SHARE"])
    match_mod.OT_MAX_AB = float(vals["OT_MAX_AB"])
    match_mod.OT_CHROMA_GAIN = float(vals["OT_CHROMA_GAIN"])
    match_mod.GRID_SIGMA = float(vals["GRID_SIGMA"])
    match_mod.CONF_K = float(vals["CONF_K"])
    match_mod.NEUTRAL_TINT_MAX = (
        float(vals["NEUTRAL_TINT_SHADOW"]),
        float(vals["NEUTRAL_TINT_MID"]),
        float(vals["HL_TINT_MAX"]),
    )
    match_mod.HL_TINT_MAX = float(vals["HL_TINT_MAX"])
    match_mod.ANCHOR_AMOUNT = float(vals["ANCHOR_AMOUNT"])
    match_mod.ANCHOR_RADIUS = float(vals["ANCHOR_RADIUS"])
    match_mod.SKIN_GRID_SIGMA = float(vals["SKIN_GRID_SIGMA"])
    match_mod.PROTECT_AMOUNT = float(vals["PROTECT_AMOUNT"])
    match_mod.SKIN_WB_MAX_DEG = float(vals["SKIN_WB_MAX_DEG"])
    match_mod.GAMUT_SOFT = float(vals["GAMUT_SOFT"])
    if hasattr(match_mod, "NEUTRAL_CAST_STRENGTH"):
        match_mod.NEUTRAL_CAST_STRENGTH = float(vals["NEUTRAL_CAST_STRENGTH"])
        match_mod.HL_CAST_CLEAN = float(vals["HL_CAST_CLEAN"])
        match_mod.HL_SPEC_ROLLOFF = float(vals["HL_SPEC_ROLLOFF"])


# ------------------------------------------------------------------ Fast Exact In-Memory Evaluator
def _small(img, side=METRIC_SIDE):
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img.astype(np.float32), (max(1, int(w * s)), max(1, int(h * s))),
                      interpolation=cv2.INTER_AREA).astype(np.float64)


def _lab(img):
    return cs.display709_to_oklab(np.clip(img, 0, 1).reshape(-1, 3))


def _kmeans_palette(lab, k=6):
    cv2.setRNGSeed(0)
    data = lab.astype(np.float32)
    if len(data) > 12000:
        step = len(data) // 12000
        data = data[::step]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1e-4)
    _, labels, centers = cv2.kmeans(data, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(labels.ravel(), minlength=k) / len(labels)
    return centers.astype(np.float64), w


def _palette_dist_precomp(lab, cr, wr, k=6):
    import itertools
    c, w = _kmeans_palette(lab, k)
    best = 1e9
    for perm in itertools.permutations(range(k)):
        d = np.linalg.norm(c[list(perm)] - cr, axis=1)
        v = float(np.sum(d * (w[list(perm)] + wr) / 2.0))
        if v < best:
            best = v
    return best * 100.0


def _swd_precomp(lab, b_proj, dirs, q):
    rng = np.random.default_rng(0)
    n = min(12000, len(lab))
    a = lab[rng.choice(len(lab), n, replace=False)]
    a_proj = a @ dirs.T
    diffs = [np.abs(np.quantile(a_proj[:, j], q) - b_proj[:, j]).mean() for j in range(dirs.shape[0])]
    return float(np.mean(diffs) * 100.0)


def _zones(lab):
    q = np.quantile(lab[:, 0], [1 / 3, 2 / 3])
    idx = [lab[:, 0] <= q[0], (lab[:, 0] > q[0]) & (lab[:, 0] <= q[1]), lab[:, 0] > q[1]]
    return np.array([lab[i].mean(axis=0) for i in idx])


def _prepare_cases(case_dicts):
    """Preload and precompute immutable source/reference features once per worker."""
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(48, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    q_swd = np.linspace(0, 1, 150)
    pct_tone = np.linspace(5, 95, 19)

    cst_cache = {}
    ref_cache = {}
    src_cache = {}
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
            # Skin detection: either explicit synthetic ground-truth skin mask or YuNet face detector
            explicit_mask = None
            faces = []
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
            disp_s = _small(disp)
            li_s = _lab(disp_s)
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
            lab_ref = _lab(_small(scene))
            cr, wr = _kmeans_palette(lab_ref, 6)
            z_ref = _zones(lab_ref)
            tone_ref = np.percentile(lab_ref[:, 0], pct_tone)
            b_sub = lab_ref[np.random.default_rng(1).choice(len(lab_ref), min(12000, len(lab_ref)), replace=False)]
            b_proj = np.column_stack([np.quantile(b_sub @ dirs[j], q_swd) for j in range(dirs.shape[0])])
            sw_lab = cs.display709_to_oklab(np.array([s.rgb for s in ra.swatches])) if ra.swatches else None
            anchors = [s.rgb for s in ra.swatches] if ra.kind != "film_still" else None
            ref_cache[rpath] = {
                "kind": ra.kind, "tgt": tgt, "tgt_skin": tgt_skin, "anchors": anchors,
                "cr": cr, "wr": wr, "z_ref": z_ref, "tone_ref": tone_ref,
                "b_proj": b_proj, "sw_lab": sw_lab,
            }

        gt_lab = None
        if c.get("gt") and os.path.isfile(c["gt"]):
            gt_rgb = _small(grade._downscale(ref.load_rgb(c["gt"])))
            if gt_rgb.shape[:2] == src_cache[skey]["disp_s"].shape[:2]:
                gt_lab = _lab(gt_rgb)

        prepared.append({
            "meta": c, "src": src_cache[skey], "ref": ref_cache[rpath],
            "gt_lab": gt_lab, "dirs": dirs, "q_swd": q_swd, "pct_tone": pct_tone,
        })
    return prepared


def eval_one_case(item, match_mod=match) -> dict:
    meta = item["meta"]
    src = item["src"]
    rf = item["ref"]
    disp = src["disp"]
    pre_mask = src["pre_mask"]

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

    gm = match_mod.build_model(
        bal, src_mask, skin_model, rf["tgt"], rf["tgt_skin"],
        separate=True, protect=True, swatches=rf["anchors"],
    )
    table = match_mod.bake_lut(gm)
    ms = (time.perf_counter() - t0) * 1000.0

    # Render at 100% and 70% (exact AE model)
    bal_s = pb.apply(src["disp_s"])
    out100_s = lutmod.apply(table, bal_s)
    out70_s = bal_s + 0.7 * (out100_s - bal_s)
    lo100 = _lab(out100_s)
    li = src["li_s"]

    # 1. Color & Tone metrics (g100)
    tone = float(np.abs(np.percentile(lo100[:, 0], item["pct_tone"]) - rf["tone_ref"]).mean() * 100.0)
    z = _zones(lo100)
    cast_smh = float(np.linalg.norm(z[:, 1:] - rf["z_ref"][:, 1:], axis=1).mean() * 100.0)
    pal = _palette_dist_precomp(lo100, rf["cr"], rf["wr"], 6)
    swd = _swd_precomp(lo100, rf["b_proj"], item["dirs"], item["q_swd"])

    swatch = None
    if rf["sw_lab"] is not None:
        c8, _ = _kmeans_palette(lo100, 8)
        swatch = float(np.mean([np.linalg.norm(c8 - s, axis=1).min() for s in rf["sw_lab"]]) * 100.0)

    gt_de = None
    if item["gt_lab"] is not None:
        # Exclude skin pixels on cast synthetic rooms where skin is intentionally protected
        gt_de = float(np.linalg.norm(lo100 - item["gt_lab"], axis=1).mean() * 100.0)

    # 2. Bright near-neutral pink % & chroma (sky / white walls / glare)
    m_hi = (li[:, 0] > 0.70) & (np.hypot(li[:, 1], li[:, 2]) < 0.04)
    hi_pink = None
    hi_chroma = None
    if m_hi.sum() >= 30:
        o_hi = lo100[m_hi]
        hi_pink = float(((o_hi[:, 1] > 0.02) & (o_hi[:, 1] > o_hi[:, 2])).mean() * 100.0)
        hi_chroma = float(np.hypot(o_hi[:, 1], o_hi[:, 2]).mean() * 100.0)

    # 3. Tinted room non-skin bright ceiling residual cast (for synthetic_skin with cast)
    room_resid = None
    if meta.get("has_room_cast") and meta.get("pool") == "synthetic_skin":
        # Top strip [:36] on 240px synthetic room is the white wall carrying room cast
        top_n = max(1, int(out100_s.shape[0] * 36 / 240))
        bw_o = _lab(out100_s[:top_n])
        bw_r = _lab(_small(grade._downscale(ref.load_rgb(meta["reference"])))[:top_n])
        room_resid = float(np.linalg.norm(bw_o[:, 1:].mean(0) - bw_r[:, 1:].mean(0)) * 100.0)

    # 4. Multi-race skin fidelity (evaluated at panel default 70%)
    skin_shift = None
    skin_c_dev = None
    if pre_mask.sum() >= 50:
        out70_full = bal + 0.7 * (lutmod.apply(table, bal) - bal)
        a_sk = cs.display709_to_oklab(disp[pre_mask])
        b_sk = cs.display709_to_oklab(out70_full[pre_mask])
        ha = float(np.degrees(np.arctan2(a_sk[:, 2].mean(), a_sk[:, 1].mean())))
        hb = float(np.degrees(np.arctan2(b_sk[:, 2].mean(), b_sk[:, 1].mean())))
        if 38.0 <= ha <= 60.0:
            # Healthy input skin: penalise any hue drift away from input
            skin_shift = abs((hb - ha + 180.0) % 360.0 - 180.0)
        else:
            # Cast-damaged input skin (e.g. clip4 at 13.9 deg): score distance outside healthy corridor [38..60]
            skin_shift = 0.0 if (38.0 <= hb <= 60.0) else min(
                abs((38.0 - hb + 180.0) % 360.0 - 180.0),
                abs((60.0 - hb + 180.0) % 360.0 - 180.0),
            )
        c_ratio = float(np.hypot(*b_sk.mean(0)[1:]) / max(np.hypot(*a_sk.mean(0)[1:]), 1e-6))
        skin_c_dev = max(0.0, abs(c_ratio - 1.0) - 0.20)

    # 5. Anti-banding LUT smoothness & new highlight clipping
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

    # Grey ramp reversal check (fast 256 steps; threshold 5e-4 catches visible inversions, not tiny FP ripple)
    ramp = np.linspace(0, 1, 256)[:, None] * np.ones((1, 3))
    ry = lutmod.apply(table, ramp) @ np.array([0.2126, 0.7152, 0.0722])
    ramp_rev = int(np.sum(np.diff(ry) < -5e-4))

    hi_out = (out100_s >= 254.5 / 255).any(axis=-1).mean()
    hi_in = (src["disp_s"] >= 254.5 / 255).any(axis=-1).mean()
    clip_new = max(0.0, float(hi_out - hi_in) * 100.0)

    return {
        "id": meta["id"], "pool": meta["pool"], "ms": ms,
        "tone": tone, "cast_smh": cast_smh, "palette": pal, "swd": swd,
        "swatch": swatch, "gt_de": gt_de, "hi_pink": hi_pink, "hi_chroma": hi_chroma,
        "room_resid": room_resid, "skin_shift": skin_shift, "skin_c_dev": skin_c_dev,
        "slope_max": slope_max, "foot_p99": foot_p99, "foot_steep": foot_steep,
        "ramp_rev": ramp_rev, "clip_new": clip_new,
    }


def summarize_and_score(rows: list[dict]) -> dict:
    """Balanced multi-criteria objective (lower is better)."""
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
    skin_over5 = float(np.mean([max(0.0, r["skin_shift"] - 4.5) ** 2 for r in rows if r.get("skin_shift") is not None] or [0.0]))
    skin_c_dev = mean_of("skin_c_dev")
    foot_steep = mean_of("foot_steep")
    foot_p99 = mean_of("foot_p99")
    slope_max = max_of("slope_max")
    ramp_rev = sum(r["ramp_rev"] for r in rows)
    clip_new = mean_of("clip_new")
    ms_mean = mean_of("ms")
    ms_max = max_of("ms")

    # Normalized multi-criteria composite score (balanced around typical scales)
    s_fidelity = (
        0.26 * (tone / 4.5)
        + 0.26 * (pal / 5.0)
        + 0.28 * (swd / 2.6)
        + 0.12 * (swatch / 5.5 if swatch > 0 else 1.0)
        + 0.08 * (gt_de / 5.0 if gt_de > 0 else 1.0)
    )
    s_neutral = (
        0.35 * (cast_smh / 1.8)
        + 0.45 * (hi_pink / 15.0)
        + 0.20 * (room_resid / 2.5 if room_resid > 0 else 0.5)
    )
    s_skin = (
        0.55 * (skin_mean / 3.0)
        + 0.30 * skin_over5
        + 0.15 * (skin_c_dev / 0.10)
    )
    ramp_rev_mean = float(np.mean([r["ramp_rev"] for r in rows])) if rows else 0.0
    s_smooth = (
        0.35 * (foot_steep / 2.5)
        + 0.35 * (foot_p99 / 3.5)
        + 0.12 * max(0.0, slope_max - 9.0)
        + 0.08 * (clip_new / 1.0)
        + 0.25 * ramp_rev_mean
    )
    s_speed = max(0.0, (ms_mean - 700.0) / 500.0) + max(0.0, (ms_max - 1500.0) / 500.0)

    score = 0.45 * s_fidelity + 0.20 * s_neutral + 0.17 * s_skin + 0.15 * s_smooth + 0.03 * s_speed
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
            "foot_steep_mean": round(foot_steep, 3), "foot_p99_mean": round(foot_p99, 3),
            "slope_max": round(slope_max, 2), "ramp_rev": int(ramp_rev),
            "clip_new_mean": round(clip_new, 3),
            "ms_mean": round(ms_mean, 1), "ms_max": round(ms_max, 1),
        },
        "n_cases": len(rows),
    }


# Multiprocessing worker state
_WORKER_CASES = None


def _worker_init(case_dicts):
    global _WORKER_CASES
    _WORKER_CASES = _prepare_cases(case_dicts)


def _worker_eval_chunk(args):
    vec, indices = args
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

    def evaluate(self, vec: np.ndarray) -> dict:
        v = np.clip(np.asarray(vec, dtype=np.float64), LOWS, HIGHS)
        futs = [self.pool.submit(_worker_eval_chunk, (v, ch)) for ch in self.chunks]
        rows = []
        for f in futs:
            rows.extend(f.result())
        return summarize_and_score(rows)

    def close(self):
        self.pool.shutdown(wait=True)


def evaluate_external_engine(engine_dir: str, split: str) -> dict:
    """Evaluate an untouched engine checkout (e.g. git archive bbffbf3) in an isolated subprocess."""
    code = f"""
import json, sys, os
sys.path.insert(0, {engine_dir!r})
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
# Load manifest and evaluate using engine_dir's peniruwarna_engine
from peniruwarna_engine import colorspace as cs, grade, lut as lutmod, match, reference as ref, skin
import calibrate as cal
cal.cs = cs; cal.grade = grade; cal.lutmod = lutmod; cal.match = match; cal.ref = ref; cal.skin = skin
man = json.load(open({MANIFEST_PATH!r}))
cases = [c for c in man['cases'] if c['split'] == {split!r}]
prep = cal._prepare_cases(cases)
rows = [cal.eval_one_case(item, match) for item in prep]
print(json.dumps(cal.summarize_and_score(rows)))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ Baselines
def run_baselines(v2_engine: str, workers: int):
    man = json.load(open(MANIFEST_PATH))
    tr_cases = [c for c in man["cases"] if c["split"] == "train"]
    ho_cases = [c for c in man["cases"] if c["split"] == "holdout"]

    print(f"Measuring literal v2 ({v2_engine}) on train ({len(tr_cases)}) & holdout ({len(ho_cases)})...")
    v2_tr = evaluate_external_engine(v2_engine, "train")
    v2_ho = evaluate_external_engine(v2_engine, "holdout")

    print("Measuring Fase 1 baseline on train & holdout...")
    ev_tr = ParallelEvaluator(tr_cases, workers=workers)
    ev_ho = ParallelEvaluator(ho_cases, workers=workers)
    try:
        f1_tr = ev_tr.evaluate(FASE1_VEC)
        f1_ho = ev_ho.evaluate(FASE1_VEC)
    finally:
        ev_tr.close()
        ev_ho.close()

    res = {
        "v2_train": v2_tr, "v2_holdout": v2_ho,
        "fase1_train": f1_tr, "fase1_holdout": f1_ho,
        "fase1_params": dict(zip(PARAM_NAMES, FASE1_VEC.tolist())),
    }
    with open(BASELINE_PATH, "w") as f:
        json.dump(res, f, indent=2)
    print(f"v2     train={v2_tr['score']:.5f}  holdout={v2_ho['score']:.5f}  (hi_pink ho={v2_ho['metrics']['hi_pink_mean']:.1f}%, skin_max={v2_ho['metrics']['skin_shift_max']:.2f} deg)")
    print(f"fase1  train={f1_tr['score']:.5f}  holdout={f1_ho['score']:.5f}  (hi_pink ho={f1_ho['metrics']['hi_pink_mean']:.1f}%, skin_max={f1_ho['metrics']['skin_shift_max']:.2f} deg)")


# ------------------------------------------------------------------ Fase 3: Long-Running CPU Optimizer
def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + rng.uniform(size=n)) / n
    return LOWS + out * (HIGHS - LOWS)


def run_optimize(workers: int, n_lhs: int, de_gens: int, de_pop: int, polish_budget: int, max_minutes: float):
    man = json.load(open(MANIFEST_PATH))
    tr_cases = [c for c in man["cases"] if c["split"] == "train"]
    t_start = time.time()
    deadline = t_start + max_minutes * 60.0
    rng = np.random.default_rng(20261206)

    ev = ParallelEvaluator(tr_cases, workers=workers)
    history = []
    eval_count = 0

    def evaluate_and_log(vec, stage):
        nonlocal eval_count
        eval_count += 1
        r = ev.evaluate(vec)
        entry = {
            "eval": eval_count, "stage": stage, "score": r["score"],
            "subscores": r["subscores"], "metrics": r["metrics"],
            "vec": [round(float(x), 5) for x in vec],
        }
        history.append(entry)
        return r, entry

    def save_ckpt(best_entry, stage):
        elapsed = (time.time() - t_start) / 60.0
        ckpt = {
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage, "evals": eval_count, "elapsed_min": round(elapsed, 2),
            "disk_pct": round(disk_used_pct(), 1),
            "best_score": best_entry["score"],
            "best_params": dict(zip(PARAM_NAMES, best_entry["vec"])),
            "best_metrics": best_entry["metrics"],
            "best_subscores": best_entry["subscores"],
            "trace_tail": [{"eval": h["eval"], "stage": h["stage"], "score": h["score"]} for h in history[-40:]],
        }
        with open(CHECKPOINT_PATH, "w") as f:
            json.dump(ckpt, f, indent=2)
        print(
            f"[ckpt eval={eval_count:4d} {stage:8s} {elapsed:5.1f}m disk={ckpt['disk_pct']:.0f}%] "
            f"best={best_entry['score']:.5f} tone={best_entry['metrics']['tone']:.2f} "
            f"pal={best_entry['metrics']['palette']:.2f} swd={best_entry['metrics']['swd']:.2f} "
            f"sw={best_entry['metrics']['swatch']:.2f} pink={best_entry['metrics']['hi_pink_mean']:.1f}% "
            f"skinMax={best_entry['metrics']['skin_shift_max']:.2f} steep={best_entry['metrics']['foot_steep_mean']:.2f}%",
            flush=True,
        )

    try:
        # Eval 0: Fase 1 starting point
        _, best = evaluate_and_log(FASE1_VEC, "init")
        save_ckpt(best, "init")

        # Stage A: Global Latin Hypercube Sampling
        lhs_vecs = latin_hypercube(n_lhs, len(PARAM_SPEC), rng)
        pool_entries = [best]
        for vec in lhs_vecs:
            if time.time() >= deadline or disk_used_pct() >= DISK_STOP_PCT:
                break
            _, ent = evaluate_and_log(vec, "lhs")
            pool_entries.append(ent)
            if ent["score"] < best["score"]:
                best = ent
            if eval_count % 25 == 0:
                save_ckpt(best, "lhs")
        save_ckpt(best, "lhs_done")

        # Stage B: Differential Evolution (DE/current-to-best/1/bin) seeded from top LHS + Fase 1
        pool_entries.sort(key=lambda e: e["score"])
        pop_vecs = [np.array(e["vec"], dtype=np.float64) for e in pool_entries[:de_pop]]
        pop_scores = [e["score"] for e in pool_entries[:de_pop]]
        best_vec = np.array(best["vec"], dtype=np.float64)

        for gen in range(de_gens):
            if time.time() >= deadline or disk_used_pct() >= DISK_STOP_PCT:
                break
            F = float(rng.uniform(0.35, 0.75))
            CR = 0.72
            for i in range(len(pop_vecs)):
                if time.time() >= deadline:
                    break
                idxs = [k for k in range(len(pop_vecs)) if k != i]
                r1, r2 = rng.choice(idxs, 2, replace=False)
                mutant = pop_vecs[i] + F * (best_vec - pop_vecs[i]) + F * (pop_vecs[r1] - pop_vecs[r2])
                mutant = np.clip(mutant, LOWS, HIGHS)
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
                if eval_count % 25 == 0:
                    save_ckpt(best, f"de_g{gen+1}")
        save_ckpt(best, "de_done")

        # Stage C: Coordinate / Pattern Search Local Polish
        cur_vec = best_vec.copy()
        cur_score = best["score"]
        steps = 0.08 * (HIGHS - LOWS)
        polish_used = 0
        for round_i in range(4):
            if time.time() >= deadline or polish_used >= polish_budget:
                break
            improved_any = False
            for j in rng.permutation(len(PARAM_SPEC)):
                if time.time() >= deadline or polish_used >= polish_budget:
                    break
                for sign in (-1.0, 1.0):
                    cand = cur_vec.copy()
                    cand[j] = np.clip(cand[j] + sign * steps[j], LOWS[j], HIGHS[j])
                    if abs(cand[j] - cur_vec[j]) < 1e-6:
                        continue
                    _, ent = evaluate_and_log(cand, f"pol_r{round_i+1}")
                    polish_used += 1
                    if ent["score"] < cur_score:
                        cur_vec = cand
                        cur_score = ent["score"]
                        best = ent
                        improved_any = True
                        break
                    if eval_count % 25 == 0:
                        save_ckpt(best, f"pol_r{round_i+1}")
            steps *= 0.5
            if not improved_any:
                break
        save_ckpt(best, "polish_done")

        # Stage D: Ablation Check per Parameter Group on Calibration Set
        print("Running group ablation check on Calibration Set...", flush=True)
        ablation = []
        pruned_vec = cur_vec.copy()
        pruned_score = cur_score
        for grp in PARAM_GROUPS:
            test_vec = pruned_vec.copy()
            grp_idx = [i for i, p in enumerate(PARAM_SPEC) if p[4] == grp]
            for i in grp_idx:
                test_vec[i] = FASE1_VEC[i]
            r_ab = ev.evaluate(test_vec)
            delta = r_ab["score"] - pruned_score  # positive = keeping optimized group helps!
            kept = delta >= 0.0015
            if not kept:
                pruned_vec = test_vec
                pruned_score = r_ab["score"]
            ablation.append({"group": grp, "revert_score": r_ab["score"], "gain": round(delta, 5), "kept": kept})
            print(f"  ablation {grp:18s}: revert_score={r_ab['score']:.5f} gain={delta:+.5f} -> {'KEEP' if kept else 'REVERT'}", flush=True)

        # Save final post-ablation candidate in checkpoint
        final_res = ev.evaluate(pruned_vec)
        final_entry = {
            "eval": eval_count, "stage": "final_ablated", "score": final_res["score"],
            "subscores": final_res["subscores"], "metrics": final_res["metrics"],
            "vec": [round(float(x), 5) for x in pruned_vec],
        }
        ckpt = json.load(open(CHECKPOINT_PATH))
        ckpt["ablation"] = ablation
        ckpt["final_score"] = final_res["score"]
        ckpt["final_params"] = dict(zip(PARAM_NAMES, final_entry["vec"]))
        ckpt["final_metrics"] = final_res["metrics"]
        ckpt["final_subscores"] = final_res["subscores"]
        with open(CHECKPOINT_PATH, "w") as f:
            json.dump(ckpt, f, indent=2)
        print(f"Optimization + ablation done in {(time.time() - t_start)/60.0:.1f} min. Final train score={final_res['score']:.5f}")
    finally:
        ev.close()


# ------------------------------------------------------------------ Holdout Validation & Accept/Reject Gate
def run_validate(v2_engine: str, workers: int):
    man = json.load(open(MANIFEST_PATH))
    ho_cases = [c for c in man["cases"] if c["split"] == "holdout"]
    tr_cases = [c for c in man["cases"] if c["split"] == "train"]
    ckpt = json.load(open(CHECKPOINT_PATH))
    cand_params = ckpt.get("final_params") or ckpt["best_params"]
    cand_vec = np.array([cand_params[k] for k in PARAM_NAMES], dtype=np.float64)

    base = json.load(open(BASELINE_PATH)) if os.path.isfile(BASELINE_PATH) else None
    if base is None:
        v2_ho = evaluate_external_engine(v2_engine, "holdout")
        v2_tr = evaluate_external_engine(v2_engine, "train")
    else:
        v2_ho = base["v2_holdout"]
        v2_tr = base["v2_train"]

    ev_ho = ParallelEvaluator(ho_cases, workers=workers)
    ev_tr = ParallelEvaluator(tr_cases, workers=workers)
    try:
        f1_ho = ev_ho.evaluate(FASE1_VEC)
        f1_tr = ev_tr.evaluate(FASE1_VEC)
        v3_ho = ev_ho.evaluate(cand_vec)
        v3_tr = ev_tr.evaluate(cand_vec)
    finally:
        ev_ho.close()
        ev_tr.close()

    # Strict Accept/Reject gate on LOCKED HOLDOUT SET:
    # 1. Must beat v2 on Holdout composite score
    # 2. Must NOT regress holdout skin_shift_max > 5.5 deg or skin_shift_mean > v2 + 0.5
    # 3. Must NOT regress holdout hi_pink_mean > v2
    # 4. Must NOT regress holdout foot_steep_mean > v2 + 1.0 or ramp_rev > 0
    # 5. Must keep engine speed fast (mean < 1500 ms, max < 2000 ms)
    v2m, f1m, v3m = v2_ho["metrics"], f1_ho["metrics"], v3_ho["metrics"]
    checks = {
        "beats_v2_holdout_score": v3_ho["score"] < v2_ho["score"],
        "skin_max_safe": v3m["skin_shift_max"] <= max(5.5, v2m["skin_shift_max"]),
        "skin_mean_no_regress": v3m["skin_shift_mean"] <= v2m["skin_shift_mean"] + 0.5,
        "hi_pink_improved": v3m["hi_pink_mean"] <= v2m["hi_pink_mean"],
        "banding_no_regress": v3m["foot_steep_mean"] <= v2m["foot_steep_mean"] + 1.0 and v3m["ramp_rev"] <= max(v2m["ramp_rev"], 2),
        "speed_safe": v3m["ms_mean"] < 1500.0 and v3m["ms_max"] < 2000.0,
    }
    # Also compare v3 calibrated vs Fase 1 on Holdout: pick whichever is strictly better on Holdout!
    v3_beats_f1 = v3_ho["score"] < f1_ho["score"]
    accepted = all(checks.values()) and v3_beats_f1
    winner = "v3_calibrated" if accepted else ("fase1_selective_neutral" if f1_ho["score"] < v2_ho["score"] else "v2")

    out = {
        "winner": winner, "accepted_v3_params": accepted, "v3_beats_fase1_holdout": v3_beats_f1,
        "checks": checks,
        "train": {"v2": v2_tr, "fase1": f1_tr, "v3": v3_tr},
        "holdout": {"v2": v2_ho, "fase1": f1_ho, "v3": v3_ho},
        "candidate_params": cand_params,
    }
    with open(VALIDATION_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print("=== HOLDOUT VALIDATION RESULTS ===")
    for tag, d in [("v2   ", v2_ho), ("fase1", f1_ho), ("v3   ", v3_ho)]:
        m = d["metrics"]
        print(
            f"{tag} score={d['score']:.5f} | tone={m['tone']:.2f} pal={m['palette']:.2f} swd={m['swd']:.2f} "
            f"sw={m['swatch']:.2f} gt={m['gt_de']:.2f} | pink={m['hi_pink_mean']:.1f}% "
            f"skin={m['skin_shift_mean']:.2f}/{m['skin_shift_max']:.2f}deg | steep={m['foot_steep_mean']:.2f}% "
            f"p99={m['foot_p99_mean']:.2f} rev={m['ramp_rev']} | ms={m['ms_mean']:.0f}/{m['ms_max']:.0f}"
        )
    print("Checks:", json.dumps(checks))
    print("Winner:", winner, "| v3 beats Fase 1 on Holdout:", v3_beats_f1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-synthetic")
    p_dl = sub.add_parser("download-real")
    p_dl.add_argument("--target", type=int, default=36)
    sub.add_parser("build-manifest")
    p_base = sub.add_parser("baseline")
    p_base.add_argument("--v2-engine", required=True)
    p_base.add_argument("--workers", type=int, default=8)
    p_opt = sub.add_parser("optimize")
    p_opt.add_argument("--workers", type=int, default=8)
    p_opt.add_argument("--lhs", type=int, default=280)
    p_opt.add_argument("--de-gens", type=int, default=22)
    p_opt.add_argument("--de-pop", type=int, default=28)
    p_opt.add_argument("--polish", type=int, default=200)
    p_opt.add_argument("--max-minutes", type=float, default=100.0)
    p_val = sub.add_parser("validate")
    p_val.add_argument("--v2-engine", required=True)
    p_val.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.cmd == "build-synthetic":
        build_synthetic()
    elif a.cmd == "download-real":
        download_real(a.target)
    elif a.cmd == "build-manifest":
        build_manifest()
    elif a.cmd == "baseline":
        run_baselines(a.v2_engine, a.workers)
    elif a.cmd == "optimize":
        run_optimize(a.workers, a.lhs, a.de_gens, a.de_pop, a.polish, a.max_minutes)
    elif a.cmd == "validate":
        run_validate(a.v2_engine, a.workers)


if __name__ == "__main__":
    main()

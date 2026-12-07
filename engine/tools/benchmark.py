"""Local grading benchmark: every clip x every reference -> metrics + contact sheets.

    .venv/bin/python engine/tools/benchmark.py --tag v1_baseline
    .venv/bin/python engine/tools/benchmark.py --tag v2_upgraded --compare v1_baseline

Output goes to <repo>/.audit/<tag>/ (gitignored). Footage folders are only read:
frames are extracted with ffmpeg into .audit/frames/ (8-bit PNG, like AE exportFrame).

The graded picture is rendered the way After Effects renders the 5 [PW] layers:
camera frame -> CST LUT (trilinear 33^3) -> Pre-Balance gains -> Film Match LUT, mixed
by Match Strength (layer opacity).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# --engine <dir>: benchmark another engine checkout (e.g. `git archive HEAD engine`) for a fair v1 rerun.
ENGINE = (os.path.abspath(sys.argv[sys.argv.index("--engine") + 1]) if "--engine" in sys.argv
          else os.path.join(REPO, "engine"))
sys.path.insert(0, ENGINE)

from peniruwarna_engine import colorspace as cs  # noqa: E402
from peniruwarna_engine import grade, lut as lutmod, match, skin  # noqa: E402
from peniruwarna_engine import reference as ref  # noqa: E402

AUDIT = os.path.join(REPO, ".audit")
PALETTE_DIR = os.path.join(REPO, "Film Color Palette")
CLIPS = [  # (id, path, seconds, log, gamut, vf_extra)
    ("clip1", os.path.join(REPO, "Clip Film", "1.mp4"), 3.0, "rec709", "rec709", None),
    ("clip4", os.path.join(REPO, "Clip Film", "4.mp4"), 3.0, "rec709", "rec709", None),
    ("slog3", os.path.join(REPO, "REAL SLOG", "Sony A7S III movie XAVC HS PP 8 0EV.MP4"), 2.0,
     "slog3", "sgamut3cine", None),
    ("waterfall", os.path.join(REPO, "REAL SLOG", "9960514-hd_1920_1080_30fps.mp4"), 15.0,
     "slog3", "sgamut3cine", None),
    ("arri_4s", os.path.join(REPO, "REAL SLOG", "Skin Colour.mov"), 4.4,
     "arri_logc3", "awg3", "crop=iw*0.74:ih:iw*0.26:0"),
    ("arri_7s", os.path.join(REPO, "REAL SLOG", "Skin Colour.mov"), 7.4,
     "arri_logc3", "awg3", "crop=iw*0.74:ih:iw*0.26:0"),
]
UI_DEFAULTS = {"strength": 0.7, "separateSkin": True, "protectSkin": True}
METRIC_SIDE = 480
PANEL_H = 540


# ------------------------------------------------------------------ inputs
def extract_frames():
    out = os.path.join(AUDIT, "frames")
    os.makedirs(out, exist_ok=True)
    frames = []
    for cid, path, t, log, gamut, vf_extra in CLIPS:
        if not os.path.isfile(path):
            print("skip (missing):", path)
            continue
        png = os.path.join(out, cid + ".png")
        if not os.path.isfile(png):
            filt = (vf_extra + "," if vf_extra else "") + "scale='min(1920,iw)':-2"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", path, "-frames:v", "1",
                            "-vf", filt, png], check=True)
        frames.append((cid, png, log, gamut))
    return frames


def references():
    names = sorted(n for n in os.listdir(PALETTE_DIR) if n.lower().endswith(ref.SUPPORTED_EXT))
    return [(os.path.splitext(n)[0].replace(" ", "").replace("(", "_").replace(")", ""), os.path.join(PALETTE_DIR, n))
            for n in names]


# ------------------------------------------------------------------ render (AE model)
def render(frame, recipe, strength):
    cst = recipe["layers"]["cstIn"]
    disp = frame if cst["identity"] else lutmod.apply(lutmod.read_cube(cst["lutPath"]), frame)
    gains = 2.0 ** np.array(recipe["layers"]["preBalance"]["channelStops"])
    bal = np.clip(disp * gains, 0, 1)
    graded = lutmod.apply(lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"]), bal)
    return disp, bal + strength * (graded - bal), bal


# ------------------------------------------------------------------ metrics
def _small(img, side=METRIC_SIDE):
    h, w = img.shape[:2]
    s = side / max(h, w)
    return img if s >= 1 else cv2.resize(img.astype(np.float32), (int(w * s), int(h * s)),
                                         interpolation=cv2.INTER_AREA).astype(np.float64)


def lab_of(img):
    return cs.display709_to_oklab(np.clip(img, 0, 1).reshape(-1, 3))


def zones(lab):
    q = np.quantile(lab[:, 0], [1 / 3, 2 / 3])
    idx = [lab[:, 0] <= q[0], (lab[:, 0] > q[0]) & (lab[:, 0] <= q[1]), lab[:, 0] > q[1]]
    return np.array([lab[i].mean(axis=0) for i in idx])          # 3 zones x (L, a, b)


def zone_metrics(lab, lab_ref):
    z, zr = zones(lab), zones(lab_ref)
    de = np.linalg.norm(z - zr, axis=1) * 100                    # OKLab dE x100 per zone
    dab = np.linalg.norm(z[:, 1:] - zr[:, 1:], axis=1) * 100     # colour cast only (split-toning)
    pct = np.linspace(5, 95, 19)
    tone = np.abs(np.percentile(lab[:, 0], pct) - np.percentile(lab_ref[:, 0], pct)).mean() * 100
    return {"tone": tone, "dE_shadow": de[0], "dE_mid": de[1], "dE_high": de[2],
            "cast_shadow": dab[0], "cast_mid": dab[1], "cast_high": dab[2]}


def palette(lab, k=6, seed=0):
    cv2.setRNGSeed(seed)
    data = lab.astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, labels, centers = cv2.kmeans(data, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(labels.ravel(), minlength=k) / len(labels)
    return centers.astype(np.float64), w


def palette_distance(lab, lab_ref, k=6):
    """Optimal 1:1 matching of k dominant colours, weighted by area. OKLab dE x100."""
    c, w = palette(lab, k)
    cr, wr = palette(lab_ref, k)
    best = None
    for perm in itertools.permutations(range(k)):
        d = np.linalg.norm(c[list(perm)] - cr, axis=1)
        v = float(np.sum(d * (w[list(perm)] + wr) / 2))
        best = v if best is None or v < best else best
    return best * 100


def swatch_distance(lab, swatches):
    """Mean distance of each reference swatch to its nearest graded dominant colour (k=8)."""
    if not swatches:
        return None
    c, _ = palette(lab, 8)
    sw = cs.display709_to_oklab(np.array([s.rgb for s in swatches]))
    return float(np.mean([np.linalg.norm(c - s, axis=1).min() for s in sw]) * 100)


def sliced_wasserstein(lab, lab_ref, n_proj=64, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    a = lab[rng.choice(len(lab), min(n, len(lab)), replace=False)]
    b = lab_ref[rng.choice(len(lab_ref), min(n, len(lab_ref)), replace=False)]
    dirs = rng.normal(size=(n_proj, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    q = np.linspace(0, 1, 200)
    return float(np.mean([np.abs(np.quantile(a @ d, q) - np.quantile(b @ d, q)).mean() for d in dirs]) * 100)


def clip_metrics(img, base):
    hi = (img >= 254.5 / 255).any(axis=-1)
    lo = (img <= 0.5 / 255).all(axis=-1)
    hue_break = ((img >= 254.5 / 255).any(axis=-1) & (img < 250 / 255).any(axis=-1))  # one channel hard-clipped
    hi_b = (base >= 254.5 / 255).any(axis=-1)
    hb_b = ((base >= 254.5 / 255).any(axis=-1) & (base < 250 / 255).any(axis=-1))
    return {"clip_hi": hi.mean() * 100, "clip_hi_new": max(0.0, hi.mean() - hi_b.mean()) * 100,
            "crush": lo.mean() * 100, "sat_clip": hue_break.mean() * 100,
            "sat_clip_new": max(0.0, hue_break.mean() - hb_b.mean()) * 100}


def neutral_hi_metrics(disp, out):
    """Bright near-neutral input (sky, white walls): how much colour the grade paints on it."""
    li, lo = lab_of(disp), lab_of(out)
    m = (li[:, 0] > 0.7) & (np.hypot(li[:, 1], li[:, 2]) < 0.04)
    if m.sum() < 50:
        return {"hi_px": float(m.mean() * 100)}
    o = lo[m]
    pink = (o[:, 1] > 0.02) & (o[:, 1] > o[:, 2])
    return {"hi_px": float(m.mean() * 100), "hi_chroma": float(np.hypot(o[:, 1], o[:, 2]).mean() * 100),
            "hi_pink_pct": float(pink.mean() * 100)}


def skin_metrics(disp, out, ref_hue):
    faces = skin.detect_faces(disp)
    model = skin.build_model(disp, faces) if faces else None
    if model is None:
        return {"faces": 0}
    mask = skin.skin_mask(disp, model)
    if mask.sum() < 50:
        return {"faces": len(faces)}
    a, b = lab_of(disp)[mask.reshape(-1)], lab_of(out)[mask.reshape(-1)]
    ha = float(np.degrees(np.arctan2(a[:, 2].mean(), a[:, 1].mean())))
    hb = float(np.degrees(np.arctan2(b[:, 2].mean(), b[:, 1].mean())))
    lo_c, hi_c = match.SKIN_CORRIDOR if hasattr(match, "SKIN_CORRIDOR") else (38.0, 60.0)
    corridor_err = 0.0 if (lo_c <= hb <= hi_c) else min(
        abs((lo_c - hb + 180.0) % 360.0 - 180.0),
        abs((hi_c - hb + 180.0) % 360.0 - 180.0),
    )
    d = {"faces": len(faces), "skin_hue_in": ha, "skin_hue_out": hb, "skin_hue_shift": abs((hb - ha + 180) % 360 - 180),
         "skin_corridor_err": float(corridor_err),
         "skin_dE": float(np.linalg.norm(b.mean(0) - a.mean(0)) * 100),
         "skin_chroma_ratio": float(np.hypot(*b.mean(0)[1:]) / max(np.hypot(*a.mean(0)[1:]), 1e-6))}
    hi_sk = a[:, 0] > 0.70
    if hi_sk.sum() >= 30:
        d["skin_hi_chroma_ratio"] = float(
            np.hypot(b[hi_sk, 1], b[hi_sk, 2]).mean() / max(np.hypot(a[hi_sk, 1], a[hi_sk, 2]).mean(), 1e-6)
        )
    if ref_hue is not None:
        d["skin_hue_vs_ref"] = abs((hb - ref_hue + 180) % 360 - 180)
    return d


def lut_smoothness(table, footage=None):
    n = round(len(table) ** (1 / 3))
    t = table.reshape(n, n, n, 3)
    d2 = [np.abs(np.diff(t, 2, axis=ax)) for ax in range(3)]
    d1 = [np.abs(np.diff(t, 1, axis=ax)) * (n - 1) for ax in range(3)]   # slope vs input
    d2max = max(float(x.max()) for x in d2)
    d2p99 = max(float(np.percentile(x, 99)) for x in d2)
    slope = max(float(x.max()) for x in d1)
    # Grey ramp + 6 hue ramps through the LUT: count luminance reversals and max kink.
    ramp = np.linspace(0, 1, 1024)
    tests = [np.stack([ramp] * 3, 1)]
    for hue in [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1)]:
        tests.append(np.clip(ramp[:, None] * np.array(hue, float) + (1 - np.array(hue)) * ramp[:, None] * 0.25, 0, 1))
    rev, kink = 0, 0.0
    for r in tests:
        y = lutmod.apply(table, r) @ np.array([0.2126, 0.7152, 0.0722])
        dy = np.diff(y)
        rev += int(np.sum(dy < -1e-4))
        kink = max(kink, float(np.abs(np.diff(dy)).max() * 1024))
    res = {"lut_d2_max": d2max, "lut_d2_p99": d2p99, "lut_slope_max": slope, "ramp_reversals": rev,
           "ramp_kink": kink}
    if footage is not None:
        # Banding risk where the footage actually lives: steepest edge of the LUT cell under each pixel.
        node = np.zeros((n, n, n))
        for ax, d in enumerate(d1):
            pad = [(0, 0)] * 3 + [(0, 0)]
            pad[ax] = (0, 1)
            node = np.maximum(node, np.pad(d, pad, mode="edge").max(axis=-1))
        i = np.clip(np.floor(np.clip(footage, 0, 1).reshape(-1, 3) * (n - 1)).astype(int), 0, n - 2)
        cell = node[i[:, 2], i[:, 1], i[:, 0]]                                  # [b, g, r]
        res["foot_slope_p99"] = float(np.percentile(cell, 99))
        res["foot_steep_pct"] = float((cell > 4).mean() * 100)
    return res


# ------------------------------------------------------------------ contact sheet
def _label(img, text):
    bar = np.full((34, img.shape[1], 3), 31, np.uint8)
    cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return np.concatenate([bar / 255.0, img], axis=0)


def _fit_h(img, h=PANEL_H):
    s = h / img.shape[0]
    return cv2.resize(img.astype(np.float32), (max(1, int(img.shape[1] * s)), h),
                      interpolation=cv2.INTER_AREA).astype(np.float64)


def sheet(panels, path, max_w=None, jpeg_quality=90):
    gap = np.full((PANEL_H + 34, 6, 3), 0.05)
    row = []
    for title, img in panels:
        row += [_label(_fit_h(img), title), gap]
    out = np.concatenate(row[:-1], axis=1)
    if max_w and out.shape[1] > max_w:
        s = max_w / out.shape[1]
        out = cv2.resize(out.astype(np.float32), (max_w, max(1, int(out.shape[0] * s))),
                         interpolation=cv2.INTER_AREA).astype(np.float64)
    bgr = (np.clip(out[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    if path.lower().endswith((".jpg", ".jpeg")):
        cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    else:
        cv2.imwrite(path, bgr)


def save_png(path, rgb):
    cv2.imwrite(path, (np.clip(rgb[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8))


def write_comparison(cmp_dir, old_tag, new_tag, old_rows, new_rows, holdout_path=None,
                     old_label=None, new_label=None, cmp_report=None):
    """Write COMPARISON markdown comparing old_tag vs new_tag (+ optional Holdout summary)."""
    old_map = {r["case"]: r for r in old_rows}
    old_ver = old_tag.split("_")[0]
    new_ver = new_tag.split("_")[0]
    old_hdr = old_label or f"{old_ver} Lama"
    new_hdr = new_label or f"{new_ver} Baru"
    fname = cmp_report or f"COMPARISON_{old_ver.upper()}_{new_ver.upper()}.md"
    L = [
        f"# Perbandingan {old_hdr} vs {new_hdr}",
        "",
        "Jarak dalam OKLab x100, Film Match 100 % (lebih kecil = lebih mirip referensi). "
        "Kulit = geser hue kulit pada default panel (70 %, Separate + Protect). "
        "Banding = % piksel footage di sel LUT > 4x. Pink = % netral terang yang keluar kemerahan.",
        f"Gambar perbandingan di folder ini berformat JPEG kualitas 90 % (lebar maks 1920 px): "
        f"`[Referensi] | [{old_hdr}] | [{new_hdr}]`.",
        "",
        f"## {len(new_rows)} Kasus Lokal",
        "",
        f"| Kasus | Tone {old_hdr}->{new_hdr} | Palet | Swatch | SWD | Geser hue kulit | Slope p99 | Banding % | Pink % | ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in new_rows:
        o = old_map.get(r["case"])
        if not o:
            continue
        og, ng = o["g100"], r["g100"]
        os_, ns = o["skin"], r["skin"]
        ou, nu = o["lut"], r["lut"]
        onh, nnh = o.get("neutral_hi", {}), r.get("neutral_hi", {})
        sw = "-" if "swatch" not in ng else f"{_f(og.get('swatch'))}->{_f(ng.get('swatch'))}"
        sk = "-" if "skin_hue_shift" not in ns else f"{_f(os_.get('skin_hue_shift'))}->{_f(ns.get('skin_hue_shift'))}"
        L.append(
            f"| {r['case']} | {_f(og['tone'])}->{_f(ng['tone'])} | {_f(og['palette'])}->{_f(ng['palette'])} | "
            f"{sw} | {_f(og['swd'], 2)}->{_f(ng['swd'], 2)} | {sk} | "
            f"{_f(ou['foot_slope_p99'])}->{_f(nu['foot_slope_p99'])} | "
            f"{_f(ou['foot_steep_pct'])}->{_f(nu['foot_steep_pct'])} | "
            f"{_f(onh.get('hi_pink_pct'))}->{_f(nnh.get('hi_pink_pct'))} | "
            f"{o['ms']:.0f}->{r['ms']:.0f} |"
        )

    def avg(rows, fn):
        vals = [fn(r) for r in rows if fn(r) is not None]
        return float(np.mean(vals)) if vals else 0.0

    def mx(rows, fn):
        vals = [fn(r) for r in rows if fn(r) is not None]
        return float(np.max(vals)) if vals else 0.0

    L += [
        "",
        f"## Ringkasan {len(new_rows)} Kasus Lokal",
        "",
        f"| Metrik | {old_hdr} | {new_hdr} |",
        "|---|---|---|",
        f"| Tone (rata-rata) | {avg(old_rows, lambda r: r['g100']['tone']):.2f} | {avg(new_rows, lambda r: r['g100']['tone']):.2f} |",
        f"| Palet (rata-rata) | {avg(old_rows, lambda r: r['g100']['palette']):.2f} | {avg(new_rows, lambda r: r['g100']['palette']):.2f} |",
        f"| Swatch Palette Card (rata-rata) | {avg(old_rows, lambda r: r['g100'].get('swatch')):.2f} | {avg(new_rows, lambda r: r['g100'].get('swatch')):.2f} |",
        f"| Distribusi warna SWD (rata-rata) | {avg(old_rows, lambda r: r['g100']['swd']):.2f} | {avg(new_rows, lambda r: r['g100']['swd']):.2f} |",
        f"| Geser hue kulit clip1 (rata-rata, deg) | {avg([r for r in old_rows if r['clip']=='clip1'], lambda r: r['skin'].get('skin_hue_shift')):.2f} | {avg([r for r in new_rows if r['clip']=='clip1'], lambda r: r['skin'].get('skin_hue_shift')):.2f} |",
        f"| Hue kulit clip4 (in->out rata-rata, deg; koridor sehat 38-60) | {avg([r for r in old_rows if r['clip']=='clip4'], lambda r: r['skin'].get('skin_hue_in')):.1f}->{avg([r for r in old_rows if r['clip']=='clip4'], lambda r: r['skin'].get('skin_hue_out')):.1f} | {avg([r for r in new_rows if r['clip']=='clip4'], lambda r: r['skin'].get('skin_hue_in')):.1f}->{avg([r for r in new_rows if r['clip']=='clip4'], lambda r: r['skin'].get('skin_hue_out')):.1f} |",
        f"| Rasio chroma highlight dahi clip4 (anti-dahi perak) | - | {avg([r for r in new_rows if r['clip']=='clip4'], lambda r: r['skin'].get('skin_hi_chroma_ratio')):.2f} |",
        f"| Slope LUT p99 di footage (maks) | {mx(old_rows, lambda r: r['lut']['foot_slope_p99']):.2f} | {mx(new_rows, lambda r: r['lut']['foot_slope_p99']):.2f} |",
        f"| Piksel di sel curam >4x (maks %) | {mx(old_rows, lambda r: r['lut']['foot_steep_pct']):.2f} | {mx(new_rows, lambda r: r['lut']['foot_steep_pct']):.2f} |",
        f"| Slope LUT node-ke-node (maks) | {mx(old_rows, lambda r: r['lut']['lut_slope_max']):.2f} | {mx(new_rows, lambda r: r['lut']['lut_slope_max']):.2f} |",
        f"| Langit S-Log3 pink (rata-rata %) | {avg([r for r in old_rows if r['clip']=='slog3'], lambda r: r['neutral_hi'].get('hi_pink_pct')):.2f} | {avg([r for r in new_rows if r['clip']=='slog3'], lambda r: r['neutral_hi'].get('hi_pink_pct')):.2f} |",
        f"| Netral terang clip1 pink (rata-rata %) | {avg([r for r in old_rows if r['clip']=='clip1'], lambda r: r['neutral_hi'].get('hi_pink_pct')):.2f} | {avg([r for r in new_rows if r['clip']=='clip1'], lambda r: r['neutral_hi'].get('hi_pink_pct')):.2f} |",
        f"| Netral terang clip4 pink (rata-rata %) | {avg([r for r in old_rows if r['clip']=='clip4'], lambda r: r['neutral_hi'].get('hi_pink_pct')):.2f} | {avg([r for r in new_rows if r['clip']=='clip4'], lambda r: r['neutral_hi'].get('hi_pink_pct')):.2f} |",
        f"| Waktu engine (rata-rata / maks ms) | {avg(old_rows, lambda r: r['ms']):.0f} / {mx(old_rows, lambda r: r['ms']):.0f} | {avg(new_rows, lambda r: r['ms']):.0f} / {mx(new_rows, lambda r: r['ms']):.0f} |",
    ]
    if holdout_path and os.path.isfile(holdout_path):
        val = json.load(open(holdout_path))
        if "holdout_v41" in val:
            ho = val["holdout_v41"]
            ho_orig = val["holdout_orig_metric"]
            ho30 = val["holdout_orig30"]
            L += [
                "",
                f"## Skor Holdout Validation Set ({ho['v4_main']['n_cases']} kasus terkunci)",
                "",
                "| Metrik Holdout | v4 (main) | v4.1 Pre-Cal | v4.1 Kalibrasi |",
                "|---|---|---|---|",
                f"| Composite v4.1 (lebih kecil lebih baik) | {ho['v4_main']['score']:.5f} | {ho['v41_pre_cal']['score']:.5f} | {ho['v41_calibrated']['score']:.5f} |",
                f"| Composite orig v4 (39 kasus) | {ho_orig['v4_main']['score']:.5f} | {ho_orig['v41_pre_cal']['score']:.5f} | {ho_orig['v41_calibrated']['score']:.5f} |",
                f"| Composite orig v4 (30 kasus lama) | {ho30['v4_main']['score']:.5f} | {ho30['v41_pre_cal']['score']:.5f} | {ho30['v41_calibrated']['score']:.5f} |",
            ]
            for k in ("tone", "palette", "swd", "swatch", "gt_de", "cast_smh", "cast_tone", "cast_pink",
                      "desat_c90_over", "hi_pink_mean", "skin_shift_mean", "skin_c_dev",
                      "foot_steep_mean", "foot_p99_mean", "ramp_rev", "ms_mean"):
                L.append(f"| {k} | {ho['v4_main']['metrics'][k]} | {ho['v41_pre_cal']['metrics'][k]} | {ho['v41_calibrated']['metrics'][k]} |")
            L += ["", f"Keputusan gate Holdout: winner = `{val['winner']}` (accepted_v41 = `{val['accepted_v41']}`)."]
        elif "holdout_expanded" in val:
            ho = val["holdout_expanded"]
            L += [
                "",
                f"## Skor Holdout Validation Set ({ho['v3']['n_cases']} kasus terkunci)",
                "",
                "| Metrik Holdout | v3 Lama | v4 Pre-Cal | v4 Kalibrasi |",
                "|---|---|---|---|",
                f"| Composite score (lebih kecil lebih baik) | {ho['v3']['score']:.5f} | {ho['v4_pre_cal']['score']:.5f} | {ho['v4_calibrated']['score']:.5f} |",
            ]
            for k in ("tone", "palette", "swd", "swatch", "gt_de", "hi_pink_mean",
                      "skin_shift_mean", "skin_c_dev", "foot_steep_mean", "foot_p99_mean", "ramp_rev", "ms_mean"):
                L.append(f"| {k} | {ho['v3']['metrics'][k]} | {ho['v4_pre_cal']['metrics'][k]} | {ho['v4_calibrated']['metrics'][k]} |")
            L += ["", f"Keputusan gate Holdout: winner = `{val['winner']}` (accepted_v4 = `{val['accepted_v4']}`)."]
        elif "holdout" in val:
            ho = val["holdout"]
            L += [
                "",
                f"## Skor Holdout Validation Set ({ho['v2']['n_cases']} kasus terkunci)",
                "",
                "| Metrik Holdout | v2 Lama | Fase 1 | v3 Kalibrasi |",
                "|---|---|---|---|",
                f"| Composite score (lebih kecil lebih baik) | {ho['v2']['score']:.5f} | {ho['fase1']['score']:.5f} | {ho['v3']['score']:.5f} |",
            ]
            for k in ("tone", "palette", "swd", "swatch", "gt_de", "hi_pink_mean",
                      "skin_shift_mean", "skin_shift_max", "foot_steep_mean", "foot_p99_mean", "ms_mean"):
                L.append(f"| {k} | {ho['v2']['metrics'][k]} | {ho['fase1']['metrics'][k]} | {ho['v3']['metrics'][k]} |")
            L += ["", f"Keputusan gate Holdout: winner = `{val['winner']}` (accepted_v3_params = `{val['accepted_v3_params']}`)."]
    with open(os.path.join(cmp_dir, fname), "w") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------ main
def run(tag, compare=None, compact=False, holdout_path=None,
        cmp_dir_name=None, old_label=None, new_label=None, cmp_report=None):
    import shutil
    root = os.path.join(AUDIT, tag)
    if compact:
        os.makedirs(os.path.join(root, "luts"), exist_ok=True)
    else:
        for sub in ("sheets", "graded", "luts"):
            os.makedirs(os.path.join(root, sub), exist_ok=True)
    frames = extract_frames()
    refs = references()
    rows = []
    cmp_dir = os.path.join(AUDIT, cmp_dir_name or ("%s_comparison" % tag.split("_")[0])) if compare else None
    if cmp_dir:
        os.makedirs(cmp_dir, exist_ok=True)
    for (cid, fpath, log, gamut), (rid, rpath) in itertools.product(frames, refs):
        case = cid + "__" + rid
        req = {"source": {"framePath": fpath, "colorSpace": {"log": log, "gamut": gamut}},
               "reference": {"path": rpath, "kind": "auto"}, "options": dict(UI_DEFAULTS),
               "output": {"dir": os.path.join(root, "luts"), "name": case}}
        t0 = time.perf_counter()
        recipe, warns = grade.run_match(req)
        ms = (time.perf_counter() - t0) * 1000
        frame = grade._downscale(ref.load_rgb(fpath))
        disp, out70, bal = render(frame, recipe, UI_DEFAULTS["strength"])
        _, out100, _ = render(frame, recipe, 1.0)
        ra = ref.analyze(rpath)
        scene = ra.scene_pixels_2d()
        lab_ref = lab_of(_small(scene))
        row = {"case": case, "clip": cid, "ref": rid, "kind": ra.kind, "ms": ms,
               "warnings": [w["code"] for w in warns]}
        for name, img in (("cst", disp), ("g70", out70), ("g100", out100)):
            lab = lab_of(_small(img))
            m = zone_metrics(lab, lab_ref)
            m["palette"] = palette_distance(lab, lab_ref)
            m["swd"] = sliced_wasserstein(lab, lab_ref)
            sw = swatch_distance(lab, ra.swatches)
            if sw is not None:
                m["swatch"] = sw
            row[name] = m
        row["clip_g100"] = clip_metrics(out100, disp)
        row["clip_g70"] = clip_metrics(out70, disp)
        ref_hue = recipe["layers"]["skinTweak"]["referenceSkinHueDeg"]
        row["skin"] = skin_metrics(disp, out70, ref_hue)
        row["neutral_hi"] = neutral_hi_metrics(disp, out100)
        row["lut"] = lut_smoothness(lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"]), bal)
        if not recipe["layers"]["cstIn"]["identity"]:
            row["cst_lut_err"] = float(np.abs(lutmod.apply(lutmod.read_cube(recipe["layers"]["cstIn"]["lutPath"]), frame)
                                              - cs.cst_to_rec709(frame, log, gamut)).max())
        rows.append(row)
        if not compact:
            save_png(os.path.join(root, "graded", case + ".png"), out70)
            orig_title = "Footage Asli (%s)" % ("S-Log3" if log != "rec709" else "Rec.709")
            cst_title = "Setelah CST Rec.709" + (" (identitas)" if log == "rec709" else "")
            sheet([(orig_title, frame), (cst_title, disp), ("Referensi " + rid, ra.image),
                   ("Hasil peniruwarna %s (70%%)" % tag.split("_")[0], out70)],
                  os.path.join(root, "sheets", case + ".png"))
        if compare:
            old = os.path.join(AUDIT, compare, "graded", case + ".png")
            if os.path.isfile(old):
                ext = ".jpg" if compact else ".png"
                old_lbl = old_label or ("%s Lama" % compare.split("_")[0])
                new_lbl = new_label or ("v3 Kalibrasi" if tag.startswith("v3") else ("%s Baru" % tag.split("_")[0]))
                sheet([("Referensi " + rid, ra.image), (old_lbl, ref.load_rgb(old)),
                       (new_lbl, out70)],
                      os.path.join(cmp_dir, case + ext),
                      max_w=1920 if compact else None, jpeg_quality=90)
        if compact:
            # Remove temporary LUT/preset files immediately after metrics are recorded to save disk
            for fn in os.listdir(os.path.join(root, "luts")):
                os.remove(os.path.join(root, "luts", fn))
        print("%-22s %5.0f ms  palette %.1f -> %.1f  swd %.2f -> %.2f" % (
            case, ms, row["cst"]["palette"], row["g100"]["palette"], row["cst"]["swd"], row["g100"]["swd"]))
    if compact and os.path.isdir(os.path.join(root, "luts")):
        shutil.rmtree(os.path.join(root, "luts"))
    with open(os.path.join(root, "metrics.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)
    write_report(root, tag, rows)
    if compare and cmp_dir:
        old_metrics_p = os.path.join(AUDIT, compare, "metrics.json")
        if os.path.isfile(old_metrics_p):
            write_comparison(cmp_dir, compare, tag, json.load(open(old_metrics_p)), rows, holdout_path,
                             old_label=old_label, new_label=new_label, cmp_report=cmp_report)
    return rows


def _f(v, d=1):
    return "-" if v is None else ("%." + str(d) + "f") % v


def write_report(root, tag, rows):
    L = ["# Benchmark %s" % tag, "",
         "Semua jarak dalam OKLab x100 (lebih kecil = lebih mirip referensi). `cst` = sebelum grade, "
         "`g100` = Film Match 100 %, `g70` = default panel (70 %, Separate + Protect skin).", "",
         "## Kemiripan dengan referensi (sebelum -> sesudah 100 %)", "",
         "| Kasus | Tone | dE Shadow | dE Mid | dE High | Cast S/M/H (g100) | Palet | Swatch | SWD | ms |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c, g = r["cst"], r["g100"]
        L.append("| %s | %s→%s | %s→%s | %s→%s | %s→%s | %s/%s/%s | %s→%s | %s | %s→%s | %.0f |" % (
            r["case"], _f(c["tone"]), _f(g["tone"]), _f(c["dE_shadow"]), _f(g["dE_shadow"]), _f(c["dE_mid"]),
            _f(g["dE_mid"]), _f(c["dE_high"]), _f(g["dE_high"]), _f(g["cast_shadow"]), _f(g["cast_mid"]),
            _f(g["cast_high"]), _f(c["palette"]), _f(g["palette"]), _f(g.get("swatch")), _f(c["swd"], 2),
            _f(g["swd"], 2), r["ms"]))
    keys = ["tone", "dE_shadow", "dE_mid", "dE_high", "cast_shadow", "cast_mid", "cast_high", "palette", "swd"]
    L += ["", "## Rata-rata", "", "| Metrik | cst | g70 | g100 |", "|---|---|---|---|"]
    for k in keys:
        L.append("| %s | %s | %s | %s |" % (k, *[_f(np.mean([r[s][k] for r in rows]), 2) for s in ("cst", "g70", "g100")]))
    sw = [r["g100"]["swatch"] for r in rows if "swatch" in r["g100"]]
    if sw:
        L.append("| swatch (palette card) | %s | %s | %s |" % (
            *[_f(np.mean([r[s]["swatch"] for r in rows if "swatch" in r[s]]), 2) for s in ("cst", "g70", "g100")],))
    L += ["", "## Kulit, clipping, kehalusan LUT", "",
          "| Kasus | Wajah | Hue kulit in→out | Geser hue | dE kulit | Chroma x | Hue vs ref | Clip hi baru % | "
          "Clip 1-kanal baru % | Crush % | LUT d2 max | Slope max | Slope p99 di footage | Piksel slope>4 % | "
          "Ramp reversal | Netral terang: chroma / % pink |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, c, u = r["skin"], r["clip_g100"], r["lut"]
        nh = r.get("neutral_hi", {})
        L.append("| %s | %s | %s→%s | %s | %s | %s | %s | %s | %s | %s | %.3f | %.2f | %.2f | %.2f | %d | %s / %s |" % (
            r["case"], s.get("faces", 0), _f(s.get("skin_hue_in")), _f(s.get("skin_hue_out")),
            _f(s.get("skin_hue_shift")), _f(s.get("skin_dE")), _f(s.get("skin_chroma_ratio"), 2),
            _f(s.get("skin_hue_vs_ref")), _f(c["clip_hi_new"], 2), _f(c["sat_clip_new"], 2), _f(c["crush"], 2),
            u["lut_d2_max"], u["lut_slope_max"], u["foot_slope_p99"], u["foot_steep_pct"], u["ramp_reversals"],
            _f(nh.get("hi_chroma"), 2), _f(nh.get("hi_pink_pct"), 1)))
    cst = [r for r in rows if "cst_lut_err" in r]
    if cst:
        n = round(len(lutmod.read_cube(os.path.join(root, "luts", cst[0]["case"] + "_cst.cube"))) ** (1 / 3)) \
            if os.path.exists(os.path.join(root, "luts", cst[0]["case"] + "_cst.cube")) else "?"
        L += ["", "CST LUT %s³ vs rumus analitik (frame S-Log3): max abs %.4f" % (n, max(r["cst_lut_err"] for r in cst))]
    L += ["", "Waktu engine `match`: rata-rata %.0f ms, maks %.0f ms." % (np.mean([r["ms"] for r in rows]),
                                                                        max(r["ms"] for r in rows))]
    with open(os.path.join(root, "metrics.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1_baseline")
    ap.add_argument("--compare", default=None, help="older tag to build [Referensi | lama | baru] sheets")
    ap.add_argument("--engine", default=None, help="engine directory to import (default: this repo)")
    ap.add_argument("--compact", action="store_true",
                    help="save comparison sheets as JPEG 90%% max 1920px and delete temp LUTs/PNGs")
    ap.add_argument("--holdout", default=None, help="optional path to calibration validation.json for report")
    ap.add_argument("--cmp-dir", default=None, help="custom comparison output directory name under .audit/")
    ap.add_argument("--old-label", default=None, help="custom header label for old version panel")
    ap.add_argument("--new-label", default=None, help="custom header label for new version panel")
    ap.add_argument("--cmp-report", default=None, help="custom comparison markdown filename")
    a = ap.parse_args()
    run(a.tag, a.compare, compact=a.compact, holdout_path=a.holdout,
        cmp_dir_name=a.cmp_dir, old_label=a.old_label, new_label=a.new_label, cmp_report=a.cmp_report)

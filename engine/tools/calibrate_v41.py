"""Tahap 5.1 (Deep Color Engine v4.1) fast validation gate, two-stage deep CPU optimizer,
and Locked Holdout validator.

Usage:
  .venv/bin/python engine/tools/calibrate_v41.py fast-check --v4-engine /tmp/pw_v4_engine/engine --workers 8
  caffeinate -i .venv/bin/python engine/tools/calibrate_v41.py optimize --workers 8 --max-minutes 285
  .venv/bin/python engine/tools/calibrate_v41.py validate --v4-engine /tmp/pw_v4_engine/engine --workers 8

Safety:
- Read-only folders (REAL SLOG/, Clip Film/, Film Color Palette/) are never modified.
- Hard disk guard (< 94% SSD) and v4.1 artifact cap (<= 95 MB).
- Hard wall-clock cap (<= 295 min), always reserving the last 10 min for Stage 3 ablation + checkpoint flush.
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
import calibrate_v4 as cal_v4  # noqa: E402

CAL_DIR = os.path.join(REPO, ".calibration_data")
AUDIT_DIR = os.path.join(REPO, ".audit")
V4_MANIFEST = os.path.join(CAL_DIR, "manifest_v4.json")
V41_FAST = os.path.join(CAL_DIR, "v41_fast_check.json")
V41_CKPT = os.path.join(CAL_DIR, "v41_checkpoints.json")
V41_VAL = os.path.join(CAL_DIR, "v41_validation.json")

DISK_STOP_PCT = 94.0
V41_CAP_MB = 95.0


def disk_used_pct() -> float:
    u = shutil.disk_usage(REPO)
    return 100.0 * (u.used / u.total)


def v41_artifacts_mb() -> float:
    total = 0.0
    for d in (os.path.join(AUDIT_DIR, "v4_1_comparison"), os.path.join(AUDIT_DIR, "v4_1_calibrated")):
        total += cal_v3.dir_size_mb(d)
    for f in (V41_FAST, V41_CKPT, V41_VAL):
        if os.path.isfile(f):
            total += os.path.getsize(f) / (1024.0 * 1024.0)
    return total


# ------------------------------------------------------------------ v4.1 Parameter Space (34 params, 6 groups)
PARAM_SPEC = [
    # Group 1: Tone & Zone Covariance
    ("TONE_WEIGHT",           0.70, 0.90, 0.734, "tone_zone"),
    ("BAND_WIDTH",            0.14, 0.25, 0.158, "tone_zone"),
    ("ZONE_COV_SHRINK",       400.0, 3000.0, 1200.0, "tone_zone"),
    ("SKIN_TONE_BLEND",       0.12, 0.50, 0.25,  "tone_zone"),
    # Group 2: Multi-Scale Sliced OT
    ("OT_AMOUNT",             0.70, 1.00, 0.99,  "multiscale_ot"),
    ("OT_L_SHARE",            0.35, 0.88, 0.80,  "multiscale_ot"),
    ("OT_MAX_AB",             0.08, 0.15, 0.103, "multiscale_ot"),
    ("OT_CHROMA_GAIN",        0.60, 1.10, 0.776, "multiscale_ot"),
    ("OT_L_SCALE",            1.00, 1.75, 1.35,  "multiscale_ot"),
    ("FINE_OT_SHARE",         0.25, 0.85, 0.55,  "multiscale_ot"),
    ("GRID_SIGMA_COARSE",     0.95, 1.65, 1.25,  "multiscale_ot"),
    ("GRID_SIGMA_FINE",       0.90, 1.55, 1.15,  "multiscale_ot"),
    ("CONF_K",                3.00, 9.00, 4.72,  "multiscale_ot"),
    # Group 3: Split-Toning, Neutral Cast & Highlights
    ("NEUTRAL_TINT_SHADOW",   0.020, 0.050, 0.040, "neutral_split"),
    ("NEUTRAL_TINT_MID",      0.015, 0.042, 0.035, "neutral_split"),
    ("HL_TINT_MAX",           0.008, 0.016, 0.015, "neutral_split"),
    ("NEUTRAL_CAST_STRENGTH", 0.55, 0.95, 0.825, "neutral_split"),
    ("HL_CAST_CLEAN",         0.55, 0.92, 0.74,  "neutral_split"),
    ("HL_SPEC_ROLLOFF",       0.72, 0.95, 0.90,  "neutral_split"),
    # Group 4: Palette Swatch Anchors & Intent
    ("ANCHOR_AMOUNT",         0.45, 0.90, 0.85,  "swatch_intent"),
    ("ANCHOR_RADIUS",         0.10, 0.13, 0.114, "swatch_intent"),
    ("DESAT_FLOOR_MIN",       0.04, 0.20, 0.064, "swatch_intent"),
    # Group 5: v4.1 Cast Skin Recovery & Desaturated Reference Obedience
    ("SKIN_CORRIDOR_CENTER",  46.0, 53.0, 49.0,  "v41_skin_desat"),
    ("SKIN_REC_COMPRESS",     0.05, 0.65, 0.35,  "v41_skin_desat"),
    ("DESAT_NEUTRAL_DAMP",    0.50, 0.98, 0.85,  "v41_skin_desat"),
    ("DESAT_ENV_PULL",        0.45, 0.98, 0.85,  "v41_skin_desat"),
    ("DESAT_CEIL_MULT",       0.65, 1.35, 0.95,  "v41_skin_desat"),
    ("DESAT_SKIN_RELAX",      0.00, 0.22, 0.12,  "v41_skin_desat"),
    # Group 6: Skin Protection, Cusp Gamut & LUT Regularizer
    ("SKIN_GRID_SIGMA",       1.10, 1.80, 1.13,  "skin_gamut_reg"),
    ("PROTECT_AMOUNT",        0.94, 0.99, 0.96,  "skin_gamut_reg"),
    ("GAMUT_SOFT_MID",        0.74, 0.88, 0.837, "skin_gamut_reg"),
    ("GAMUT_SOFT_POLE",       0.58, 0.76, 0.60,  "skin_gamut_reg"),
    ("LUT_REG_SLOPE_THR",     3.30, 4.50, 3.52,  "skin_gamut_reg"),
    ("LUT_REG_STRENGTH",      0.30, 0.68, 0.61,  "skin_gamut_reg"),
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
    m.SKIN_TONE_BLEND = float(v["SKIN_TONE_BLEND"])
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
    m.SKIN_CORRIDOR_CENTER = float(v["SKIN_CORRIDOR_CENTER"])
    m.SKIN_REC_COMPRESS = float(v["SKIN_REC_COMPRESS"])
    m.DESAT_NEUTRAL_DAMP = float(v["DESAT_NEUTRAL_DAMP"])
    m.DESAT_ENV_PULL = float(v["DESAT_ENV_PULL"])
    m.DESAT_CEIL_MULT = float(v["DESAT_CEIL_MULT"])
    m.DESAT_SKIN_RELAX = float(v["DESAT_SKIN_RELAX"])
    m.SKIN_GRID_SIGMA = float(v["SKIN_GRID_SIGMA"])
    m.PROTECT_AMOUNT = float(v["PROTECT_AMOUNT"])
    m.GAMUT_SOFT_MID = float(v["GAMUT_SOFT_MID"])
    m.GAMUT_SOFT_POLE = float(v["GAMUT_SOFT_POLE"])
    m.LUT_REG_SLOPE_THR = float(v["LUT_REG_SLOPE_THR"])
    m.LUT_REG_STRENGTH = float(v["LUT_REG_STRENGTH"])


# ------------------------------------------------------------------ Extended Cached Evaluator
def _prepare_cases_v41(case_dicts):
    prepared = cal_v4._prepare_cases(case_dicts)
    for item in prepared:
        rf = item["ref"]
        if "p90_c" not in rf:
            tl = cs.display709_to_oklab(rf["tgt"].reshape(-1, 3))
            c = np.hypot(tl[:, 1], tl[:, 2])
            p90_c = float(np.percentile(c, 90))
            rf["p90_c"] = p90_c
            rf["desat_score"] = float(skin.smoothstep(0.050, 0.018, p90_c))
            rf["ab_mean"] = tl[:, 1:].mean(axis=0)
        src = item["src"]
        if "pre_mask_s" not in src:
            pm = src["pre_mask"].astype(np.uint8)
            h_s, w_s = src["disp_s"].shape[:2]
            if pm.shape != (h_s, w_s):
                pm = cv2.resize(pm, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
            src["pre_mask_s"] = (pm > 0).reshape(-1)
    return prepared


def eval_one_case_v41(item, match_mod=match) -> dict:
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

    # Desaturated reference non-skin adherence metrics
    env_c90_over, env_ab_err = None, None
    if rf["desat_score"] > 0.5:
        env_m = ~src["pre_mask_s"]
        if env_m.sum() >= 50:
            ec = np.hypot(lo100[env_m, 1], lo100[env_m, 2])
            env_c90 = float(np.percentile(ec, 90))
            env_c90_over = max(0.0, env_c90 - 1.15 * rf["p90_c"]) * 100.0
            env_ab_err = float(np.linalg.norm(lo100[env_m, 1:].mean(axis=0) - rf["ab_mean"]) * 100.0)

    skin_shift, skin_c_dev, in_skin_c, skin_hi_c_ratio = None, None, None, None
    if pre_mask.sum() >= 50:
        out70_full = bal + 0.7 * (lutmod.apply(table, bal) - bal)
        a_sk = cs.display709_to_oklab(disp[pre_mask])
        b_sk = cs.display709_to_oklab(out70_full[pre_mask])
        c_in_sk = float(np.hypot(*a_sk.mean(0)[1:]))
        c_out_sk = float(np.hypot(*b_sk.mean(0)[1:]))
        in_skin_c = c_in_sk
        hi_sk = a_sk[:, 0] > 0.70
        if hi_sk.sum() >= 30:
            c_in_hi = float(np.hypot(a_sk[hi_sk, 1], a_sk[hi_sk, 2]).mean())
            c_out_hi = float(np.hypot(b_sk[hi_sk, 1], b_sk[hi_sk, 2]).mean())
            if c_in_hi > 0.015:
                skin_hi_c_ratio = c_out_hi / c_in_hi
        if meta.get("is_monochrome") or rf["is_mono"]:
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
        "id": meta["id"], "pool": meta["pool"], "orig_holdout": bool(meta.get("orig_holdout")),
        "has_room_cast": bool(meta.get("has_room_cast")),
        "is_desat_ref": bool(rf["desat_score"] > 0.5),
        "ms": ms,
        "tone": tone, "cast_smh": cast_smh, "palette": pal, "swd": swd,
        "swatch": swatch, "gt_de": gt_de, "hi_pink": hi_pink,
        "room_resid": room_resid, "skin_shift": skin_shift, "skin_c_dev": skin_c_dev,
        "in_skin_c": in_skin_c, "skin_hi_c_ratio": skin_hi_c_ratio,
        "env_c90_over": env_c90_over, "env_ab_err": env_ab_err,
        "slope_max": slope_max, "foot_p99": foot_p99, "foot_steep": foot_steep,
        "ramp_rev": ramp_rev, "clip_new": clip_new,
    }


def summarize_and_score_v41(rows: list[dict]) -> dict:
    """Balanced v4.1 calibration objective: fixes v4's outlier skin_over5 hijack and adds
    explicit penalties for cast-footage tone/pink regression, desaturated-ref non-skin obedience,
    anti-silver forehead, and zero ramp reversals."""
    def mean_of(k, filt=None):
        vals = [r[k] for r in rows if r.get(k) is not None and (filt is None or filt(r))]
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

    # Skip noisy hue-angle on near-achromatic input faces (in_skin_c < 0.015)
    valid_skin = [r for r in rows if r.get("skin_shift") is not None and (r.get("in_skin_c") or 0.05) >= 0.015]
    skin_mean = float(np.mean([r["skin_shift"] for r in valid_skin])) if valid_skin else 0.0
    skin_max = float(np.max([r["skin_shift"] for r in valid_skin])) if valid_skin else 0.0
    skin_over5 = float(np.mean([(min(max(0.0, r["skin_shift"] - 4.5), 10.0) / 5.0) ** 2 for r in valid_skin])) if valid_skin else 0.0
    skin_c_dev = mean_of("skin_c_dev")
    forehead_pen = float(np.mean([
        max(0.0, 0.80 - r["skin_hi_c_ratio"]) * 4.0
        for r in rows if r.get("skin_hi_c_ratio") is not None and r.get("has_room_cast")
    ] or [0.0]))

    # New v4.1 targeted terms: extreme-cast tone/pink & desaturated-ref non-skin adherence
    cast_tone = mean_of("tone", lambda r: r.get("has_room_cast"))
    cast_pink = mean_of("hi_pink", lambda r: r.get("has_room_cast"))
    desat_c90_over = mean_of("env_c90_over", lambda r: r.get("is_desat_ref"))
    desat_ab_err = mean_of("env_ab_err", lambda r: r.get("is_desat_ref"))

    foot_steep = mean_of("foot_steep")
    foot_p99 = mean_of("foot_p99")
    slope_max = max_of("slope_max")
    ramp_rev = sum(r["ramp_rev"] for r in rows)
    ramp_rev_mean = float(np.mean([r["ramp_rev"] for r in rows])) if rows else 0.0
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
        0.30 * (cast_smh / 1.8)
        + 0.40 * (hi_pink / 12.0)
        + 0.15 * (room_resid / 2.5 if room_resid > 0 else 0.5)
        + 0.15 * (cast_pink / 12.0 if cast_pink > 0 else 0.0)
    )
    s_v41_focus = (
        0.45 * (cast_tone / 3.5 if cast_tone > 0 else 0.0)
        + 0.35 * (desat_c90_over / 1.5)
        + 0.20 * (desat_ab_err / 1.5)
    )
    s_skin = (
        0.45 * (skin_mean / 3.5)
        + 0.25 * skin_over5
        + 0.15 * (skin_c_dev / 0.10)
        + 0.15 * forehead_pen
    )
    s_smooth = (
        0.28 * (foot_steep / 2.0)
        + 0.28 * (foot_p99 / 3.5)
        + 0.10 * max(0.0, slope_max - 7.5)
        + 0.06 * (clip_new / 1.0)
        + 1.50 * ramp_rev_mean
    )
    s_speed = max(0.0, (ms_mean - 6500.0) / 2000.0) + max(0.0, (ms_max - 9500.0) / 2000.0)

    score = (
        0.40 * s_fidelity
        + 0.16 * s_neutral
        + 0.14 * s_v41_focus
        + 0.14 * s_skin
        + 0.14 * s_smooth
        + 0.02 * s_speed
    )
    return {
        "score": round(float(score), 5),
        "subscores": {
            "fidelity": round(float(s_fidelity), 4),
            "neutral": round(float(s_neutral), 4),
            "v41_focus": round(float(s_v41_focus), 4),
            "skin": round(float(s_skin), 4),
            "smooth": round(float(s_smooth), 4),
            "speed": round(float(s_speed), 4),
        },
        "metrics": {
            "tone": round(tone, 3), "palette": round(pal, 3), "swd": round(swd, 3),
            "swatch": round(swatch, 3), "gt_de": round(gt_de, 3), "cast_smh": round(cast_smh, 3),
            "hi_pink_mean": round(hi_pink, 2), "hi_pink_max": round(hi_pink_max, 2),
            "cast_tone": round(cast_tone, 3), "cast_pink": round(cast_pink, 2),
            "desat_c90_over": round(desat_c90_over, 3), "desat_ab_err": round(desat_ab_err, 3),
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
    _WORKER_CASES = _prepare_cases_v41(case_dicts)


def _worker_eval_chunk(args):
    vec, indices = args
    if vec is not None:
        apply_params(vec, match)
    return [eval_one_case_v41(_WORKER_CASES[i], match) for i in indices]


class ParallelEvaluatorV41:
    def __init__(self, case_dicts, workers=8):
        self.n = len(case_dicts)
        self.workers = min(workers, self.n)
        self.chunks = [list(range(i, self.n, self.workers)) for i in range(self.workers)]
        self.pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=self.workers, initializer=_worker_init, initargs=(case_dicts,)
        )

    def evaluate(self, vec=None):
        v = None if vec is None else np.clip(np.asarray(vec, dtype=np.float64), LOWS, HIGHS)
        futs = [self.pool.submit(_worker_eval_chunk, (v, ch)) for ch in self.chunks]
        rows = []
        for f in futs:
            rows.extend(f.result())
        return summarize_and_score_v41(rows), cal_v4.summarize_and_score(rows), rows

    def close(self):
        self.pool.shutdown(wait=True)


def eval_external_engine_v41(engine_dir: str, case_dicts: list[dict]) -> tuple[dict, dict, list[dict]]:
    tmp_cases = "/tmp/pw_v41_ext_cases.json"
    with open(tmp_cases, "w") as f:
        json.dump(case_dicts, f)
    code = f"""
import json, sys
sys.path.insert(0, {engine_dir!r})
sys.path.insert(0, {TOOLS_DIR!r})
from peniruwarna_engine import colorspace as cs, grade, lut as lutmod, match, reference as ref, skin
import calibrate_v4 as c4
import calibrate_v41 as c41
c4.cs = cs; c4.grade = grade; c4.lutmod = lutmod; c4.match = match; c4.ref = ref; c4.skin = skin
c41.cs = cs; c41.grade = grade; c41.lutmod = lutmod; c41.match = match; c41.ref = ref; c41.skin = skin
cases = json.load(open({tmp_cases!r}))
prep = c41._prepare_cases_v41(cases)
rows = [c41.eval_one_case_v41(item, match) for item in prep]
print(json.dumps({{"v41": c41.summarize_and_score_v41(rows), "orig": c4.summarize_and_score(rows), "rows": rows}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    res = json.loads(p.stdout.strip().splitlines()[-1])
    return res["v41"], res["orig"], res["rows"]


# ------------------------------------------------------------------ Fase 2: Fast Validation Gate
def run_fast_check(v4_engine: str, workers: int):
    man = json.load(open(V4_MANIFEST))
    val_cases = [c for c in man["cases"] if c["split"] == "val"]
    by_id = {c["id"]: c for c in man["cases"]}
    target_ids = [
        "local_clip4__images_4", "local_clip4__images_5", "local_clip4__images_3",
        "local_clip1__images_6", "v4_mono_arri4", "v4_swatch_only_sw2", "v4_slog3_8bit_grad_tr",
    ]
    target_cases = [by_id[cid] for cid in target_ids if cid in by_id]
    # Add arri_4s__images_5 and arri_7s__images_6 explicitly
    arri_4 = os.path.join(CAL_DIR, "v4_frames", "arri_4s_clean.png")
    arri_7 = os.path.join(CAL_DIR, "v4_frames", "arri_7s_clean.png")
    pal = os.path.join(REPO, "Film Color Palette")
    if os.path.isfile(arri_4):
        target_cases.append({
            "id": "target_arri4__images_5", "pool": "v4_real_log", "split": "target",
            "orig_holdout": False, "source": arri_4, "log": "arri_logc3", "gamut": "awg3",
            "reference": os.path.join(pal, "images (5).jpeg"), "has_room_cast": False,
        })
    if os.path.isfile(arri_7):
        target_cases.append({
            "id": "target_arri7__images_6", "pool": "v4_real_log", "split": "target",
            "orig_holdout": False, "source": arri_7, "log": "arri_logc3", "gamut": "awg3",
            "reference": os.path.join(pal, "images (6).jpeg"), "has_room_cast": False,
        })

    print(f"=== FASE 2 FAST VALIDATION GATE (val={len(val_cases)}, targeted={len(target_cases)}) ===")
    v4_val_41, v4_val_orig, _ = eval_external_engine_v41(v4_engine, val_cases)
    v4_tgt_41, _, v4_tgt_rows = eval_external_engine_v41(v4_engine, target_cases)

    ev_val = ParallelEvaluatorV41(val_cases, workers=workers)
    ev_tgt = ParallelEvaluatorV41(target_cases, workers=workers)
    try:
        v41_val_41, v41_val_orig, _ = ev_val.evaluate(DEFAULT_VEC)
        v41_tgt_41, _, v41_tgt_rows = ev_tgt.evaluate(DEFAULT_VEC)
    finally:
        ev_val.close()
        ev_tgt.close()

    print(f"VAL (15 cases):")
    print(f"  v4   (main) : v41_score={v4_val_41['score']:.5f} orig_score={v4_val_orig['score']:.5f} | tone={v4_val_41['metrics']['tone']:.2f} pal={v4_val_41['metrics']['palette']:.2f} swd={v4_val_41['metrics']['swd']:.2f} pink={v4_val_41['metrics']['hi_pink_mean']:.1f}% rev={v4_val_41['metrics']['ramp_rev']}")
    print(f"  v4.1 pre-cal: v41_score={v41_val_41['score']:.5f} orig_score={v41_val_orig['score']:.5f} | tone={v41_val_41['metrics']['tone']:.2f} pal={v41_val_41['metrics']['palette']:.2f} swd={v41_val_41['metrics']['swd']:.2f} pink={v41_val_41['metrics']['hi_pink_mean']:.1f}% rev={v41_val_41['metrics']['ramp_rev']}")

    v4_map = {r["id"]: r for r in v4_tgt_rows}
    print(f"\nTARGETED CASES (v4 -> v4.1 pre-cal):")
    print(f"  {'Case':26s} | {'Tone':13s} | {'Pal':13s} | {'Pink%':13s} | {'DesatOver':11s} | {'HiC':10s} | {'Rev':5s}")
    for r in v41_tgt_rows:
        o = v4_map[r["id"]]
        pk_o = f"{o['hi_pink']:4.1f}" if o["hi_pink"] is not None else "   -"
        pk_n = f"{r['hi_pink']:4.1f}" if r["hi_pink"] is not None else "   -"
        do_o = f"{o['env_c90_over']:4.2f}" if o["env_c90_over"] is not None else "   -"
        do_n = f"{r['env_c90_over']:4.2f}" if r["env_c90_over"] is not None else "   -"
        hc_o = f"{o['skin_hi_c_ratio']:.2f}" if o["skin_hi_c_ratio"] is not None else "   -"
        hc_n = f"{r['skin_hi_c_ratio']:.2f}" if r["skin_hi_c_ratio"] is not None else "   -"
        print(f"  {r['id']:26s} | {o['tone']:5.2f}->{r['tone']:5.2f} | {o['palette']:5.2f}->{r['palette']:5.2f} | {pk_o}->{pk_n} | {do_o}->{do_n} | {hc_o}->{hc_n} | {o['ramp_rev']}->{r['ramp_rev']}")

    out = {
        "val": {"v4_41": v4_val_41, "v4_orig": v4_val_orig, "v41_41": v41_val_41, "v41_orig": v41_val_orig},
        "targeted": {"v4": v4_tgt_rows, "v41": v41_tgt_rows},
    }
    with open(V41_FAST, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nFast-check saved to {V41_FAST}")


# ------------------------------------------------------------------ Fase 3: Two-Stage Deep CPU Optimizer
def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + rng.uniform(size=n)) / n
    return LOWS + out * (HIGHS - LOWS)


def _norm_dist(a: np.ndarray, b: np.ndarray) -> float:
    span = np.maximum(HIGHS - LOWS, 1e-9)
    return float(np.linalg.norm((a - b) / span) / np.sqrt(len(a)))


def run_optimize(workers: int, max_minutes: float, n_lhs: int, de_pop: int, de_gens: int):
    max_minutes = min(max_minutes, 295.0)
    man = json.load(open(V4_MANIFEST))
    tr_cases = [c for c in man["cases"] if c["split"] == "train"]
    val_cases = [c for c in man["cases"] if c["split"] == "val"]

    t_start = time.time()
    deadline = t_start + max_minutes * 60.0
    ablation_reserve_sec = 10.0 * 60.0
    rng = np.random.default_rng(202612071)

    ev_tr = ParallelEvaluatorV41(tr_cases, workers=workers)
    ev_val = ParallelEvaluatorV41(val_cases, workers=workers)
    history = []
    eval_count = 0

    def evaluate_and_log(vec, stage):
        nonlocal eval_count
        eval_count += 1
        r41, _, _ = ev_tr.evaluate(vec)
        entry = {
            "eval": eval_count, "stage": stage, "score": r41["score"],
            "subscores": r41["subscores"], "metrics": r41["metrics"],
            "vec": [round(float(x), 5) for x in vec],
        }
        history.append(entry)
        return r41, entry

    def save_ckpt(best_entry, stage, val_res=None, basins_summary=None):
        elapsed = (time.time() - t_start) / 60.0
        ckpt = {
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage, "evals": eval_count, "elapsed_min": round(elapsed, 2),
            "disk_pct": round(disk_used_pct(), 1), "v41_mb": round(v41_artifacts_mb(), 2),
            "best_score": best_entry["score"],
            "best_params": dict(zip(PARAM_NAMES, best_entry["vec"])),
            "best_metrics": best_entry["metrics"],
            "best_subscores": best_entry["subscores"],
            "val_score": val_res["score"] if val_res else None,
            "basins": basins_summary,
            "trace_tail": [{"eval": h["eval"], "stage": h["stage"], "score": h["score"]} for h in history[-40:]],
        }
        with open(V41_CKPT, "w") as f:
            json.dump(ckpt, f, indent=2)
        m = best_entry["metrics"]
        vstr = f" val={val_res['score']:.5f}" if val_res else ""
        print(
            f"[ckpt eval={eval_count:4d} {stage:12s} {elapsed:5.1f}m disk={ckpt['disk_pct']:.0f}%] "
            f"best={best_entry['score']:.5f}{vstr} tone={m['tone']:.2f} pal={m['palette']:.2f} "
            f"swd={m['swd']:.2f} c_tone={m['cast_tone']:.2f} c_pink={m['cast_pink']:.1f}% "
            f"desat={m['desat_c90_over']:.2f} skin={m['skin_shift_mean']:.2f} rev={m['ramp_rev']}",
            flush=True,
        )

    def stop_search() -> bool:
        return (time.time() >= deadline - ablation_reserve_sec
                or disk_used_pct() >= DISK_STOP_PCT
                or v41_artifacts_mb() >= V41_CAP_MB)

    def hard_stop() -> bool:
        return (time.time() >= deadline
                or disk_used_pct() >= DISK_STOP_PCT
                or v41_artifacts_mb() >= V41_CAP_MB)

    try:
        _, best = evaluate_and_log(DEFAULT_VEC, "init")
        val_init, _, _ = ev_val.evaluate(DEFAULT_VEC)
        save_ckpt(best, "init", val_init)

        # ---- STAGE 1: Global Exploration (Scrambled LHS + Differential Evolution) ----
        lhs_vecs = latin_hypercube(n_lhs, len(PARAM_SPEC), rng)
        pool_entries = [best]
        for vec in lhs_vecs:
            if stop_search():
                break
            _, ent = evaluate_and_log(vec, "s1_lhs")
            pool_entries.append(ent)
            if ent["score"] < best["score"]:
                best = ent
            if eval_count % 20 == 0:
                save_ckpt(best, "s1_lhs")
        val_lhs, _, _ = ev_val.evaluate(np.array(best["vec"]))
        save_ckpt(best, "s1_lhs_done", val_lhs)

        # Differential Evolution (DE/current-to-best/1/bin)
        pool_entries.sort(key=lambda e: e["score"])
        pop_vecs = [np.array(e["vec"], dtype=np.float64) for e in pool_entries[:de_pop]]
        pop_scores = [e["score"] for e in pool_entries[:de_pop]]
        best_vec = np.array(best["vec"], dtype=np.float64)

        for gen in range(de_gens):
            if stop_search():
                break
            F = float(rng.uniform(0.35, 0.75))
            CR = 0.72
            for i in range(len(pop_vecs)):
                if stop_search():
                    break
                idxs = [k for k in range(len(pop_vecs)) if k != i]
                r1, r2 = rng.choice(idxs, 2, replace=False)
                mutant = np.clip(pop_vecs[i] + F * (best_vec - pop_vecs[i]) + F * (pop_vecs[r1] - pop_vecs[r2]), LOWS, HIGHS)
                cross = rng.random(len(PARAM_SPEC)) < CR
                cross[rng.integers(0, len(PARAM_SPEC))] = True
                trial = np.where(cross, mutant, pop_vecs[i])
                _, ent = evaluate_and_log(trial, f"s1_de_g{gen+1}")
                pool_entries.append(ent)
                if ent["score"] < pop_scores[i]:
                    pop_vecs[i] = trial
                    pop_scores[i] = ent["score"]
                    if ent["score"] < best["score"]:
                        best = ent
                        best_vec = trial.copy()
                if eval_count % 20 == 0:
                    save_ckpt(best, f"s1_de_g{gen+1}")
        val_de, _, _ = ev_val.evaluate(best_vec)
        save_ckpt(best, "s1_de_done", val_de)

        # Select top 4 distinct basins
        pool_entries.sort(key=lambda e: e["score"])
        basins = []
        for ent in pool_entries:
            v = np.array(ent["vec"], dtype=np.float64)
            if all(_norm_dist(v, np.array(b["vec"], dtype=np.float64)) >= 0.22 for b in basins):
                basins.append(ent)
                if len(basins) >= 4:
                    break

        # ---- STAGE 2: Sensitivity Screening + Multi-Basin Local Refinement ----
        # Screen parameter sensitivity around Basin #1
        base_v = np.array(basins[0]["vec"], dtype=np.float64)
        base_s = basins[0]["score"]
        sens = np.zeros(len(PARAM_SPEC), dtype=np.float64)
        probe_step = 0.06 * (HIGHS - LOWS)
        for j in range(len(PARAM_SPEC)):
            if stop_search():
                break
            c_hi = base_v.copy()
            c_hi[j] = np.clip(base_v[j] + probe_step[j], LOWS[j], HIGHS[j])
            _, e_hi = evaluate_and_log(c_hi, "s2_sens")
            if e_hi["score"] < best["score"]:
                best = e_hi
                basins[0] = e_hi
                base_v, base_s = c_hi.copy(), e_hi["score"]
            sens[j] = abs(e_hi["score"] - base_s)
            if eval_count % 20 == 0:
                save_ckpt(best, "s2_sens")

        # Always include v41_skin_desat + SKIN_TONE_BLEND + top sensitive params (14 total)
        must_idx = [i for i, p in enumerate(PARAM_SPEC) if p[4] == "v41_skin_desat" or p[0] == "SKIN_TONE_BLEND"]
        ranked = [int(i) for i in np.argsort(-sens) if int(i) not in must_idx]
        active_idx = (must_idx + ranked)[:14]

        def nelder_mead_subspace(start_v, start_s, sub_idx, max_evals, tag):
            """Pure-NumPy Nelder-Mead simplex refinement on a compact parameter subspace."""
            nonlocal best
            k = len(sub_idx)
            simplex = [start_v.copy()]
            fvals = [start_s]
            used = 0
            span = HIGHS - LOWS
            for j in sub_idx:
                if stop_search() or used >= max_evals:
                    break
                pt = start_v.copy()
                delta = 0.045 * span[j]
                pt[j] = np.clip(pt[j] + (delta if pt[j] + delta <= HIGHS[j] else -delta), LOWS[j], HIGHS[j])
                _, ent = evaluate_and_log(pt, tag)
                used += 1
                simplex.append(pt)
                fvals.append(ent["score"])
                if ent["score"] < best["score"]:
                    best = ent
                if eval_count % 20 == 0:
                    save_ckpt(best, tag)
            if len(simplex) < k + 1:
                bi = int(np.argmin(fvals))
                return simplex[bi], fvals[bi]
            while used < max_evals and not stop_search():
                order = np.argsort(fvals)
                simplex = [simplex[i] for i in order]
                fvals = [fvals[i] for i in order]
                centroid = np.mean(simplex[:-1], axis=0)
                xr = np.clip(centroid + 1.0 * (centroid - simplex[-1]), LOWS, HIGHS)
                _, er = evaluate_and_log(xr, tag)
                used += 1
                if er["score"] < best["score"]:
                    best = er
                if eval_count % 20 == 0:
                    save_ckpt(best, tag)
                if fvals[0] <= er["score"] < fvals[-2]:
                    simplex[-1], fvals[-1] = xr, er["score"]
                elif er["score"] < fvals[0]:
                    xe = np.clip(centroid + 2.0 * (xr - centroid), LOWS, HIGHS)
                    _, ee = evaluate_and_log(xe, tag)
                    used += 1
                    if ee["score"] < best["score"]:
                        best = ee
                    if ee["score"] < er["score"]:
                        simplex[-1], fvals[-1] = xe, ee["score"]
                    else:
                        simplex[-1], fvals[-1] = xr, er["score"]
                else:
                    xc = np.clip(centroid + 0.5 * (simplex[-1] - centroid), LOWS, HIGHS)
                    _, ec = evaluate_and_log(xc, tag)
                    used += 1
                    if ec["score"] < best["score"]:
                        best = ec
                    if ec["score"] < fvals[-1]:
                        simplex[-1], fvals[-1] = xc, ec["score"]
                    else:
                        for i in range(1, len(simplex)):
                            if stop_search() or used >= max_evals:
                                break
                            simplex[i] = np.clip(simplex[0] + 0.5 * (simplex[i] - simplex[0]), LOWS, HIGHS)
                            _, es = evaluate_and_log(simplex[i], tag)
                            used += 1
                            fvals[i] = es["score"]
                            if es["score"] < best["score"]:
                                best = es
            bi = int(np.argmin(fvals))
            return simplex[bi], fvals[bi]

        refined_basins = []
        for b_idx, b_ent in enumerate(basins):
            if stop_search():
                break
            cur_v = np.array(b_ent["vec"], dtype=np.float64)
            cur_s = b_ent["score"]
            sub = active_idx if b_idx == 0 else active_idx[:12]
            rounds = 3 if b_idx == 0 else 2
            steps = (0.07 if b_idx == 0 else 0.06) * (HIGHS - LOWS)
            tag = f"s2_b{b_idx+1}_pat"
            for _ in range(rounds):
                if stop_search():
                    break
                prev_v = cur_v.copy()
                improved = False
                for j in sub:
                    if stop_search():
                        break
                    for sign in (-1.0, 1.0):
                        cand = cur_v.copy()
                        cand[j] = np.clip(cand[j] + sign * steps[j], LOWS[j], HIGHS[j])
                        if abs(cand[j] - cur_v[j]) < 1e-6:
                            continue
                        _, ent = evaluate_and_log(cand, tag)
                        if ent["score"] < cur_s:
                            cur_v, cur_s, improved = cand, ent["score"], True
                            if ent["score"] < best["score"]:
                                best = ent
                            break
                        if eval_count % 20 == 0:
                            save_ckpt(best, tag)
                # Hooke-Jeeves pattern extrapolation step
                if improved and not stop_search():
                    pat = np.clip(cur_v + 0.8 * (cur_v - prev_v), LOWS, HIGHS)
                    _, ep = evaluate_and_log(pat, tag)
                    if ep["score"] < cur_s:
                        cur_v, cur_s = pat, ep["score"]
                        if ep["score"] < best["score"]:
                            best = ep
                steps *= 0.5
                if not improved:
                    break
            # Nelder-Mead simplex polish on top 10 subspace
            nm_budget = 70 if b_idx == 0 else 40
            if not stop_search():
                cur_v, cur_s = nelder_mead_subspace(cur_v, cur_s, active_idx[:10], nm_budget, f"s2_b{b_idx+1}_nm")
            val_b, _, _ = ev_val.evaluate(cur_v)
            refined_basins.append({"basin": b_idx + 1, "tr_score": round(cur_s, 5), "val_score": val_b["score"], "vec": cur_v})
            save_ckpt(best, f"s2_b{b_idx+1}_done", val_b,
                      [{"basin": x["basin"], "tr": x["tr_score"], "val": x["val_score"]} for x in refined_basins])

        # Pick best basin balancing Train + Validation generalization
        if refined_basins:
            refined_basins.sort(key=lambda x: 0.45 * x["tr_score"] + 0.55 * x["val_score"])
            win_vec = refined_basins[0]["vec"].copy()
        else:
            win_vec = np.array(best["vec"], dtype=np.float64)

        # ---- STAGE 3: Parameter Group Ablation on BOTH Train & Validation ----
        print("Running Stage 3 parameter group ablation on Train + Validation...", flush=True)
        ablation = []
        pruned_vec = win_vec.copy()
        pruned_tr, _, _ = ev_tr.evaluate(pruned_vec)
        pruned_va, _, _ = ev_val.evaluate(pruned_vec)
        for grp in PARAM_GROUPS:
            if hard_stop():
                break
            test_vec = pruned_vec.copy()
            for i, p in enumerate(PARAM_SPEC):
                if p[4] == grp:
                    test_vec[i] = DEFAULT_VEC[i]
            r_tr, _, _ = ev_tr.evaluate(test_vec)
            r_va, _, _ = ev_val.evaluate(test_vec)
            gain_tr = r_tr["score"] - pruned_tr["score"]
            gain_va = r_va["score"] - pruned_va["score"]
            kept = (gain_tr >= 0.0005) and (gain_va >= -0.002)
            if not kept:
                pruned_vec, pruned_tr, pruned_va = test_vec, r_tr, r_va
            ablation.append({"group": grp, "gain_tr": round(gain_tr, 5), "gain_va": round(gain_va, 5), "kept": kept})
            print(f"  ablation {grp:16s}: gain_tr={gain_tr:+.5f} gain_va={gain_va:+.5f} -> {'KEEP' if kept else 'REVERT'}", flush=True)

        ckpt = json.load(open(V41_CKPT))
        ckpt["stage"] = "done"
        ckpt["ablation"] = ablation
        ckpt["final_score"] = pruned_tr["score"]
        ckpt["final_val_score"] = pruned_va["score"]
        ckpt["final_params"] = dict(zip(PARAM_NAMES, [round(float(x), 5) for x in pruned_vec]))
        ckpt["final_metrics"] = pruned_tr["metrics"]
        ckpt["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
        with open(V41_CKPT, "w") as f:
            json.dump(ckpt, f, indent=2)
        print(f"v4.1 optimization done in {ckpt['elapsed_min']:.1f} min ({eval_count} evals). final_tr={pruned_tr['score']:.5f} final_va={pruned_va['score']:.5f}", flush=True)
    finally:
        ev_tr.close()
        ev_val.close()


# ------------------------------------------------------------------ Fase 4: Locked Holdout Validation
def run_validate(v4_engine: str, workers: int):
    man = json.load(open(V4_MANIFEST))
    ho_all = [c for c in man["cases"] if c["split"] == "holdout"]
    ho_orig = [c for c in ho_all if c.get("orig_holdout")]
    ckpt = json.load(open(V41_CKPT))
    cand_params = ckpt.get("final_params") or ckpt["best_params"]
    cand_vec = np.array([cand_params[k] for k in PARAM_NAMES], dtype=np.float64)

    v4_all_41, v4_all_orig, _ = eval_external_engine_v41(v4_engine, ho_all)
    v4_o30_41, v4_o30_orig, _ = eval_external_engine_v41(v4_engine, ho_orig)

    ev_all = ParallelEvaluatorV41(ho_all, workers=workers)
    ev_orig = ParallelEvaluatorV41(ho_orig, workers=workers)
    try:
        pre_all_41, pre_all_orig, _ = ev_all.evaluate(DEFAULT_VEC)
        cal_all_41, cal_all_orig, _ = ev_all.evaluate(cand_vec)
        pre_o30_41, pre_o30_orig, _ = ev_orig.evaluate(DEFAULT_VEC)
        cal_o30_41, cal_o30_orig, _ = ev_orig.evaluate(cand_vec)
    finally:
        ev_all.close()
        ev_orig.close()

    # Pick winner between v4.1_pre_cal and v4.1_calibrated using BOTH v41 and orig Holdout scores
    use_cal = (cal_all_41["score"] <= pre_all_41["score"]) and (cal_all_orig["score"] <= pre_all_orig["score"] + 0.01)
    win_all_41 = cal_all_41 if use_cal else pre_all_41
    win_all_orig = cal_all_orig if use_cal else pre_all_orig
    win_o30_orig = cal_o30_orig if use_cal else pre_o30_orig
    v4m, wm = v4_all_41["metrics"], win_all_41["metrics"]

    checks = {
        "beats_v4_holdout_v41_score": win_all_41["score"] < v4_all_41["score"],
        "beats_v4_holdout_orig_score": win_all_orig["score"] <= v4_all_orig["score"],
        "beats_v4_orig30_score": win_o30_orig["score"] <= v4_o30_orig["score"],
        "cast_tone_and_pink_improved": wm["cast_tone"] <= v4m["cast_tone"] and wm["cast_pink"] <= v4m["cast_pink"],
        "ramp_rev_zero": wm["ramp_rev"] == 0,
        "speed_within_budget": wm["ms_mean"] <= 8000.0 and wm["ms_max"] <= 10000.0,
    }
    accepted = all(checks.values())
    winner = ("v4_1_calibrated" if use_cal else "v4_1_pre_cal") if accepted else "v4"

    out = {
        "winner": winner, "accepted_v41": accepted, "use_calibrated_params": use_cal,
        "checks": checks,
        "holdout_v41": {
            "v4_main": v4_all_41, "v41_pre_cal": pre_all_41, "v41_calibrated": cal_all_41,
        },
        "holdout_orig_metric": {
            "v4_main": v4_all_orig, "v41_pre_cal": pre_all_orig, "v41_calibrated": cal_all_orig,
        },
        "holdout_orig30": {
            "v4_main": v4_o30_orig, "v41_pre_cal": pre_o30_orig, "v41_calibrated": cal_o30_orig,
        },
        "candidate_params": cand_params if use_cal else dict(zip(PARAM_NAMES, [round(float(x), 5) for x in DEFAULT_VEC])),
    }
    with open(V41_VAL, "w") as f:
        json.dump(out, f, indent=2)

    print("=== LOCKED HOLDOUT VALIDATION (39 CASES, v4.1 SCORE) ===")
    for tag, d in [("v4_main ", v4_all_41), ("v41_pre ", pre_all_41), ("v41_cal ", cal_all_41)]:
        m = d["metrics"]
        print(f"{tag} score={d['score']:.5f} | tone={m['tone']:.2f} pal={m['palette']:.2f} swd={m['swd']:.2f} c_tone={m['cast_tone']:.2f} c_pink={m['cast_pink']:.1f}% desat={m['desat_c90_over']:.2f} | pink={m['hi_pink_mean']:.1f}% skin={m['skin_shift_mean']:.2f} steep={m['foot_steep_mean']:.2f}% rev={m['ramp_rev']} | ms={m['ms_mean']:.0f}/{m['ms_max']:.0f}")
    print("=== LOCKED HOLDOUT (EXACT ORIG v4 METRIC: 39 EXPANDED / 30 ORIG) ===")
    for tag, d1, d2 in [("v4_main ", v4_all_orig, v4_o30_orig), ("v41_pre ", pre_all_orig, pre_o30_orig), ("v41_cal ", cal_all_orig, cal_o30_orig)]:
        print(f"{tag} expanded={d1['score']:.5f} | orig30={d2['score']:.5f}")
    print("Checks:", json.dumps(checks))
    print("Winner:", winner)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_fc = sub.add_parser("fast-check")
    p_fc.add_argument("--v4-engine", required=True)
    p_fc.add_argument("--workers", type=int, default=8)
    p_opt = sub.add_parser("optimize")
    p_opt.add_argument("--workers", type=int, default=8)
    p_opt.add_argument("--max-minutes", type=float, default=285.0)
    p_opt.add_argument("--lhs", type=int, default=180)
    p_opt.add_argument("--de-pop", type=int, default=22)
    p_opt.add_argument("--de-gens", type=int, default=13)
    p_val = sub.add_parser("validate")
    p_val.add_argument("--v4-engine", required=True)
    p_val.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.cmd == "fast-check":
        run_fast_check(a.v4_engine, a.workers)
    elif a.cmd == "optimize":
        run_optimize(a.workers, a.max_minutes, a.lhs, a.de_pop, a.de_gens)
    elif a.cmd == "validate":
        run_validate(a.v4_engine, a.workers)


if __name__ == "__main__":
    main()

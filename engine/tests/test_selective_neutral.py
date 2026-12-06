"""Fase 1 (M3 Opsi 2) TDD: selective neutral cast removal without shifting skin hue.

Covers:
1. Synthetic tinted rooms (magenta, cyan, tungsten, fluorescent green) with multi-tone skin.
2. Real clip4 (Clip Film/4.mp4): bright neutral/specular pink % drops sharply while skin hue shift <= 5 deg
   and skin stays natural (not desaturated/grey).
3. No regression on clip1 (neutral indoor portrait) or REAL SLOG (green forest + white sky).
"""
import subprocess

import numpy as np
import pytest

from conftest import CLIP_DIR, SLOG_DIR, fixture

REAL_SLOG = SLOG_DIR / "Sony A7S III movie XAVC HS PP 8 0EV.MP4"
from peniruwarna_engine import colorspace as cs, grade, lut as lutmod, match, reference as ref, skin


def _img(lab, h, w):
    return np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)


def _hue(lab):
    return float(np.degrees(np.arctan2(lab[..., 2].mean(), lab[..., 1].mean())))


def _hue_dist(a, b):
    return abs((a - b + 180) % 360 - 180)


def _clip_frame(tmp_out, path, name, t=3.0):
    frame = tmp_out / ("sn_%s.png" % name)
    if not frame.exists():
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(path), "-frames:v", "1",
             "-vf", "scale='min(1920,iw)':-2", str(frame)],
            check=True,
        )
    return str(frame)


def _render(frame_path, ref_path, out_dir, log="rec709", gamut="rec709", strength=0.7):
    req = {
        "source": {"framePath": frame_path, "colorSpace": {"log": log, "gamut": gamut}},
        "reference": {"path": ref_path, "kind": "auto"},
        "options": {"strength": strength, "separateSkin": True, "protectSkin": True},
        "output": {"dir": str(out_dir), "name": "sn"},
    }
    recipe, warns = grade.run_match(req)
    raw = grade._downscale(ref.load_rgb(frame_path))
    cst = recipe["layers"]["cstIn"]
    disp = raw if cst["identity"] else lutmod.apply(lutmod.read_cube(cst["lutPath"]), raw)
    gains = 2.0 ** np.array(recipe["layers"]["preBalance"]["channelStops"])
    bal = np.clip(disp * gains, 0, 1)
    table = lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"])
    out100 = lutmod.apply(table, bal)
    out_s = bal + strength * (out100 - bal)
    return disp, bal, out_s, out100, table, recipe, warns


def _neutral_hi_pink_pct(disp, out):
    li = cs.display709_to_oklab(disp.reshape(-1, 3))
    lo = cs.display709_to_oklab(out.reshape(-1, 3))
    m = (li[:, 0] > 0.7) & (np.hypot(li[:, 1], li[:, 2]) < 0.04)
    assert m.sum() >= 50
    o = lo[m]
    pink = (o[:, 1] > 0.02) & (o[:, 1] > o[:, 2])
    return float(pink.mean() * 100.0)


def _skin_stats(disp, out):
    faces = skin.detect_faces(disp)
    model = skin.build_model(disp, faces)
    assert model is not None
    mask = skin.skin_mask(disp, model).reshape(-1)
    a = cs.display709_to_oklab(disp.reshape(-1, 3))[mask]
    b = cs.display709_to_oklab(out.reshape(-1, 3))[mask]
    ha, hb = _hue(a), _hue(b)
    shift = _hue_dist(hb, ha)
    c_ratio = float(np.hypot(*b.mean(0)[1:]) / max(np.hypot(*a.mean(0)[1:]), 1e-6))
    return shift, c_ratio, ha, hb, a, b


# ------------------------------------------------------------------ synthetic tinted rooms
@pytest.mark.parametrize(
    "cast_name,cast_ab,skin_lab",
    [
        ("magenta_light_skin", (0.042, -0.018), (0.66, 0.055, 0.042)),
        ("cyan_medium_skin", (-0.036, -0.022), (0.56, 0.062, 0.062)),
        ("tungsten_dark_skin", (0.022, 0.048), (0.36, 0.048, 0.042)),
        ("fluorescent_green", (-0.038, 0.026), (0.60, 0.052, 0.048)),
    ],
)
def test_selective_neutral_cleans_tinted_room_without_shifting_skin(cast_name, cast_ab, skin_lab):
    """A strongly tinted room (neutral walls + greys) should lose >= 50 % of its cast
    toward a neutral reference while keeping protected skin hue within 5 degrees."""
    rng = np.random.default_rng(42)
    h, w = 160, 220
    lab = np.zeros((h, w, 3))
    # Tinted room walls + bright ceiling + darker shadows
    lab[..., 0] = rng.uniform(0.28, 0.86, (h, w))
    lab[..., 1] = cast_ab[0] + rng.normal(0, 0.004, (h, w))
    lab[..., 2] = cast_ab[1] + rng.normal(0, 0.004, (h, w))
    # Bright white wall strip carrying the same room cast
    lab[:35, :, 0] = rng.uniform(0.76, 0.88, (35, w))
    # Subject skin region
    smask = np.zeros((h, w), bool)
    smask[55:130, 70:150] = True
    lab[smask, 0] = skin_lab[0] + rng.normal(0, 0.02, smask.sum())
    lab[smask, 1] = skin_lab[1] + rng.normal(0, 0.005, smask.sum())
    lab[smask, 2] = skin_lab[2] + rng.normal(0, 0.005, smask.sum())

    src_img = _img(lab, h, w)
    # Neutral studio reference (clean greys/whites, same tonal spread)
    t_lab = np.zeros((h, w, 3))
    t_lab[..., 0] = rng.uniform(0.20, 0.90, (h, w))
    t_lab[..., 1:] = rng.normal(0, 0.004, (h, w, 2))
    tgt_img = _img(t_lab, h, w)

    # Build a face-like SkinModel directly from the skin patch
    s_lab_src = cs.display709_to_oklab(src_img)
    mean, cov = skin._robust_stats(s_lab_src[smask])
    s_model_in = skin.SkinModel(mean, cov, [])

    pb = match.compute_prebalance(src_img, smask, tgt_img.reshape(-1, 3), protect_skin=True)
    bal = pb.apply(src_img)
    s_lab_bal = cs.display709_to_oklab(bal)
    mean_b, cov_b = skin._robust_stats(s_lab_bal[smask])
    s_model_bal = skin.SkinModel(mean_b, cov_b, [])

    gm = match.build_model(bal, smask, s_model_bal, tgt_img, None, separate=True, protect=True)
    table = match.bake_lut(gm)
    out = lutmod.apply(table, bal)

    la_in = cs.display709_to_oklab(src_img.reshape(-1, 3))
    la_out = cs.display709_to_oklab(out.reshape(-1, 3))
    room = ~smask.reshape(-1)
    bright_wall = np.zeros((h, w), bool)
    bright_wall[:35, :] = True
    bw = bright_wall.reshape(-1)

    room_c_in = float(np.hypot(*la_in[room, 1:].mean(axis=0)))
    room_c_out = float(np.hypot(*la_out[room, 1:].mean(axis=0)))
    bw_c_in = float(np.hypot(*la_in[bw, 1:].mean(axis=0)))
    bw_c_out = float(np.hypot(*la_out[bw, 1:].mean(axis=0)))
    skin_shift = _hue_dist(_hue(la_out[smask.reshape(-1)]), _hue(la_in[smask.reshape(-1)]))

    assert room_c_out < 0.5 * room_c_in, f"{cast_name}: room chroma {room_c_in:.4f} -> {room_c_out:.4f}"
    assert bw_c_out < 0.45 * bw_c_in, f"{cast_name}: bright wall chroma {bw_c_in:.4f} -> {bw_c_out:.4f}"
    assert skin_shift <= 5.0, f"{cast_name}: skin hue shifted {skin_shift:.2f} deg"


# ------------------------------------------------------------------ Healthy Skin Corridor (unit)
def test_healthy_corridor_locks_normal_skin_and_recovers_cast_skin():
    """Healthy Fitzpatrick I..VI skin (38..60 deg) stays locked (<= 4.5 deg);
    cast-damaged skin (14 deg magenta or 85 deg green) recovers smoothly into [38..56 deg]
    uniformly across shadows, midtones and forehead highlights without chroma crushing."""
    rng = np.random.default_rng(123)
    h, w = 140, 180
    # Warm golden reference
    t_lab = np.zeros((h, w, 3))
    t_lab[..., 0] = rng.uniform(0.18, 0.90, (h, w))
    t_lab[..., 1] = 0.02 + rng.normal(0, 0.01, (h, w))
    t_lab[..., 2] = 0.05 + rng.normal(0, 0.01, (h, w))
    tgt_img = _img(t_lab, h, w)

    # 1. Healthy skin (46 deg) -> stays locked within 4.5 deg
    for L_skin, c_skin, h_deg in [(0.74, 0.048, 42.0), (0.56, 0.068, 49.0), (0.36, 0.045, 44.0)]:
        lab = np.zeros((h, w, 3))
        lab[..., 0] = rng.uniform(0.25, 0.85, (h, w))
        lab[..., 1:] = rng.normal(0, 0.008, (h, w, 2))
        smask = np.zeros((h, w), bool)
        smask[40:110, 55:125] = True
        lab[smask, 0] = L_skin + rng.normal(0, 0.02, smask.sum())
        lab[smask, 1] = c_skin * np.cos(np.radians(h_deg)) + rng.normal(0, 0.004, smask.sum())
        lab[smask, 2] = c_skin * np.sin(np.radians(h_deg)) + rng.normal(0, 0.004, smask.sum())
        src_img = _img(lab, h, w)
        mean, cov = skin._robust_stats(cs.display709_to_oklab(src_img)[smask])
        sm = skin.SkinModel(mean, cov, [])
        gm = match.build_model(src_img, smask, sm, tgt_img, None, separate=True, protect=True)
        assert gm.skin_recovery_deg == 0.0
        out = lutmod.apply(match.bake_lut(gm), src_img)
        la_in = cs.display709_to_oklab(src_img[smask])
        la_out = cs.display709_to_oklab(out[smask])
        assert _hue_dist(_hue(la_out), _hue(la_in)) <= 4.5

    # 2. Cast-damaged skin (14 deg magenta, 85 deg fluorescent green) -> recovers into [38..56 deg]
    for h_bad in (14.0, 85.0):
        lab = np.zeros((h, w, 3))
        lab[..., 0] = rng.uniform(0.25, 0.85, (h, w))
        lab[..., 1:] = rng.normal(0, 0.008, (h, w, 2))
        smask = np.zeros((h, w), bool)
        smask[35:115, 50:130] = True
        # Span shadow (0.38), midtone (0.60), and bright forehead highlight (0.78)
        lab[smask, 0] = rng.uniform(0.38, 0.80, smask.sum())
        lab[smask, 1] = 0.050 * np.cos(np.radians(h_bad)) + rng.normal(0, 0.004, smask.sum())
        lab[smask, 2] = 0.050 * np.sin(np.radians(h_bad)) + rng.normal(0, 0.004, smask.sum())
        src_img = _img(lab, h, w)
        mean, cov = skin._robust_stats(cs.display709_to_oklab(src_img)[smask])
        sm = skin.SkinModel(mean, cov, [])
        gm = match.build_model(src_img, smask, sm, tgt_img, None, separate=True, protect=True)
        assert abs(gm.skin_recovery_deg) > 15.0
        out = lutmod.apply(match.bake_lut(gm), src_img)
        la_in = cs.display709_to_oklab(src_img[smask])
        la_out = cs.display709_to_oklab(out[smask])
        h_out = _hue(la_out)
        assert 38.0 <= h_out <= 56.0, f"cast {h_bad} deg did not recover into corridor: {h_out:.1f} deg"
        # Anti-silver-forehead: bright skin highlights keep chroma (no desaturation patch)
        hi = la_in[:, 0] > 0.70
        c_in_hi = float(np.hypot(la_in[hi, 1], la_in[hi, 2]).mean())
        c_out_hi = float(np.hypot(la_out[hi, 1], la_out[hi, 2]).mean())
        assert c_out_hi / c_in_hi >= 0.75, f"highlight skin chroma crushed: {c_out_hi / c_in_hi:.2f}"


# ------------------------------------------------------------------ real clip4 regression
@pytest.mark.skipif(not (CLIP_DIR / "4.mp4").exists(), reason="Clip Film/4.mp4 not present")
@pytest.mark.parametrize("ref_name", ["images.jpeg", "images (2).jpeg", "images (6).jpeg"])
def test_clip4_recovers_skin_into_healthy_corridor_without_grey_highlights(tmp_out, ref_name):
    """clip4 input skin is cast-damaged at ~13.9 deg magenta: v3 should recover skin smoothly
    toward the healthy corridor (~33..58 deg at 70%, 38..58 deg at 100%) without turning bright
    forehead/cheek highlights grey/silver, while keeping pink % low and LUT smooth."""
    frame = _clip_frame(tmp_out, CLIP_DIR / "4.mp4", "clip4", t=3.0)
    disp, _, out70, out100, table, _, _ = _render(frame, fixture(ref_name), tmp_out)
    pink_pct = _neutral_hi_pink_pct(disp, out100)
    _, c_ratio, ha, hb70, a_sk, b70_sk = _skin_stats(disp, out70)
    _, _, _, hb100, _, _ = _skin_stats(disp, out100)

    assert 33.0 <= hb70 <= 58.0, f"clip4 {ref_name}: 70% skin hue {ha:.1f}->{hb70:.1f} deg not in healthy corridor"
    assert 38.0 <= hb100 <= 58.0, f"clip4 {ref_name}: 100% skin hue {ha:.1f}->{hb100:.1f} deg not in healthy corridor"
    assert pink_pct < 35.0, f"clip4 {ref_name}: hi_pink_pct still high ({pink_pct:.1f}%)"
    assert 0.65 <= c_ratio <= 1.35, f"clip4 {ref_name}: skin chroma ratio unnatural ({c_ratio:.2f})"
    # Anti-silver-forehead guard: bright skin highlights (L > 0.70) must NOT lose chroma relative to input/midtone
    hi_m = a_sk[:, 0] > 0.70
    mid_m = (a_sk[:, 0] >= 0.45) & (a_sk[:, 0] <= 0.70)
    hi_c_in = float(np.hypot(a_sk[hi_m, 1], a_sk[hi_m, 2]).mean())
    hi_c_out = float(np.hypot(b70_sk[hi_m, 1], b70_sk[hi_m, 2]).mean())
    mid_c_out = float(np.hypot(b70_sk[mid_m, 1], b70_sk[mid_m, 2]).mean())
    assert hi_c_out / max(hi_c_in, 1e-6) >= 0.70, f"clip4 {ref_name}: forehead highlight chroma crushed ({hi_c_out/hi_c_in:.2f})"
    assert hi_c_out >= 0.022, f"clip4 {ref_name}: forehead highlight too desaturated ({hi_c_out:.4f})"
    assert hi_c_out / max(mid_c_out, 1e-6) >= 0.60, f"clip4 {ref_name}: forehead vs midtone chroma split ({hi_c_out/mid_c_out:.2f})"
    # LUT must stay smooth
    n = 33
    t = table.reshape(n, n, n, 3)
    max_slope = max(float((np.abs(np.diff(t, axis=ax)) * (n - 1)).max()) for ax in range(3))
    assert max_slope < 10.0, f"clip4 {ref_name}: LUT max slope {max_slope:.2f}"


# ------------------------------------------------------------------ no regression on clip1 & REAL SLOG
@pytest.mark.skipif(not (CLIP_DIR / "1.mp4").exists(), reason="Clip Film/1.mp4 not present")
@pytest.mark.parametrize("ref_name", ["images.jpeg", "images (2).jpeg"])
def test_clip1_no_regression(tmp_out, ref_name):
    frame = _clip_frame(tmp_out, CLIP_DIR / "1.mp4", "clip1", t=3.0)
    disp, _, out70, out100, _, _, _ = _render(frame, fixture(ref_name), tmp_out)
    pink_pct = _neutral_hi_pink_pct(disp, out100)
    shift, c_ratio, _, _, _, _ = _skin_stats(disp, out70)
    assert pink_pct < 2.0, f"clip1 {ref_name}: hi_pink_pct regressed ({pink_pct:.1f}%)"
    assert shift <= 4.5, f"clip1 {ref_name}: skin hue shift regressed ({shift:.2f} deg)"
    assert 0.80 <= c_ratio <= 1.35


def test_tinted_room_with_colorful_reference_cleans_bright_wall_without_moving_skin():
    """Strong magenta room with bright white walls graded onto a colourful teal-orange film ref:
    bright room walls must NOT stay magenta while subject skin stays within 5 deg."""
    rng = np.random.default_rng(77)
    h, w = 160, 220
    lab = np.zeros((h, w, 3))
    lab[..., 0] = rng.uniform(0.30, 0.85, (h, w))
    lab[..., 1] = 0.045 + rng.normal(0, 0.004, (h, w))     # heavy magenta ambient room cast
    lab[..., 2] = -0.020 + rng.normal(0, 0.004, (h, w))
    lab[:40, :, 0] = rng.uniform(0.78, 0.90, (40, w))       # bright magenta-cast white wall
    smask = np.zeros((h, w), bool)
    smask[55:130, 70:150] = True
    lab[smask, 0] = 0.62 + rng.normal(0, 0.02, smask.sum())
    lab[smask, 1] = 0.058 + rng.normal(0, 0.005, smask.sum())
    lab[smask, 2] = 0.046 + rng.normal(0, 0.005, smask.sum())
    src_img = _img(lab, h, w)

    # Colourful film reference (teal shadows, warm midtones, clean neutral-cream whites)
    t_lab = np.zeros((h, w, 3))
    t_lab[..., 0] = rng.uniform(0.15, 0.92, (h, w))
    dark = t_lab[..., 0] < 0.45
    bright = t_lab[..., 0] > 0.78
    t_lab[..., 1] = np.where(bright, 0.002, np.where(dark, -0.045, 0.035)) + rng.normal(0, 0.005, (h, w))
    t_lab[..., 2] = np.where(bright, 0.008, np.where(dark, -0.030, 0.065)) + rng.normal(0, 0.005, (h, w))
    tgt_img = _img(t_lab, h, w)

    pb = match.compute_prebalance(src_img, smask, tgt_img.reshape(-1, 3), protect_skin=True)
    bal = pb.apply(src_img)
    s_lab_bal = cs.display709_to_oklab(bal)
    mean_b, cov_b = skin._robust_stats(s_lab_bal[smask])
    s_model_bal = skin.SkinModel(mean_b, cov_b, [])

    gm = match.build_model(bal, smask, s_model_bal, tgt_img, None, separate=True, protect=True)
    out = lutmod.apply(match.bake_lut(gm), bal)
    la_in = cs.display709_to_oklab(src_img.reshape(-1, 3))
    la_out = cs.display709_to_oklab(out.reshape(-1, 3))
    bw = np.zeros((h, w), bool)
    bw[:40, :] = True
    bw_out = la_out[bw.reshape(-1)]
    bw_pink = float(((bw_out[:, 1] > 0.02) & (bw_out[:, 1] > bw_out[:, 2])).mean() * 100.0)
    skin_shift = _hue_dist(_hue(la_out[smask.reshape(-1)]), _hue(la_in[smask.reshape(-1)]))
    assert bw_pink < 15.0, f"bright wall still pink: {bw_pink:.1f}% (ab={bw_out[:, 1:].mean(0)})"
    assert skin_shift <= 5.0, f"skin shifted {skin_shift:.2f} deg"


@pytest.mark.skipif(not REAL_SLOG.exists(), reason="REAL SLOG not present")
@pytest.mark.parametrize("ref_name", ["images (2).jpeg", "images (3).jpeg"])
def test_real_slog_sky_cleaner_and_foliage_keeps_look(tmp_out, ref_name):
    """v2 had slog3 sky hi_pink_pct = 17.9 % (images_2) and 26.1 % (images_3)."""
    frame = _clip_frame(tmp_out, REAL_SLOG, "slog3", t=2.0)
    disp, bal, _, out100, _, _, _ = _render(frame, fixture(ref_name), tmp_out, log="slog3", gamut="sgamut3cine")
    pink_pct = _neutral_hi_pink_pct(disp, out100)
    assert pink_pct < 10.0, f"slog3 {ref_name}: sky hi_pink_pct {pink_pct:.1f}% >= 10%"
    # Verify green foliage still shifts meaningfully toward the warm/stylized reference
    li = cs.display709_to_oklab(disp.reshape(-1, 3))
    lo = cs.display709_to_oklab(out100.reshape(-1, 3))
    foliage = (li[:, 0] > 0.2) & (li[:, 0] < 0.7) & (li[:, 1] < -0.02)
    assert foliage.sum() > 500
    shift_ab = float(np.linalg.norm(lo[foliage, 1:].mean(0) - li[foliage, 1:].mean(0)))
    assert shift_ab > 0.015, f"slog3 {ref_name}: foliage barely moved ({shift_ab:.4f})"

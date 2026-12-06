"""Tahap 5 / Deep Color v4 TDD: H1-H4 architectural regression suite."""
import subprocess

import numpy as np
import pytest

from conftest import SLOG_DIR, fixture
from peniruwarna_engine import colorspace as cs, grade, lut as lutmod, match, reference as ref, skin

WATERFALL = SLOG_DIR / "9960514-hd_1920_1080_30fps.mp4"
ARRI_MOV = SLOG_DIR / "Skin Colour.mov"


def _img(lab, h, w):
    return np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)


def _hue(lab):
    return float(np.degrees(np.arctan2(lab[..., 2].mean(), lab[..., 1].mean())))


def _hue_dist(a, b):
    return abs((a - b + 180) % 360 - 180)


def test_h1_zone_stratified_covariance_separates_shadow_and_midtone():
    """H1: Shadows desaturated/cool while midtones stay vivid warm — 3-zone covariance beats global 2x2."""
    rng = np.random.default_rng(7)
    h, w = 120, 180
    src = np.zeros((h, w, 3))
    src[..., 0] = np.tile(np.linspace(0.18, 0.85, w), (h, 1))
    src[..., 1] = rng.normal(0.0, 0.04, (h, w))
    src[..., 2] = rng.normal(0.0, 0.04, (h, w))

    tgt = src.copy()
    sh = tgt[..., 0] < 0.38
    mid = (tgt[..., 0] >= 0.40) & (tgt[..., 0] <= 0.72)
    tgt[sh, 1] = tgt[sh, 1] * 0.25 - 0.025
    tgt[sh, 2] = tgt[sh, 2] * 0.25 - 0.020
    tgt[mid, 1] = tgt[mid, 1] * 1.35 + 0.020
    tgt[mid, 2] = tgt[mid, 2] * 1.35 + 0.040

    s_img, t_img = _img(src, h, w), _img(tgt, h, w)
    gm = match.build_model(s_img, np.zeros((h, w), bool), None, t_img, None, False, False)
    assert gm.t_all.ab_matrices is not None and gm.t_all.ab_matrices.shape == (3, 2, 2)
    out = cs.display709_to_oklab(lutmod.apply(match.bake_lut(gm), s_img).reshape(-1, 3)).reshape(h, w, 3)
    sh_c = np.hypot(out[sh, 1], out[sh, 2]).mean()
    mid_c = np.hypot(out[mid, 1], out[mid, 2]).mean()
    assert mid_c > sh_c * 1.5, (sh_c, mid_c)


def test_h2_monochrome_reference_relaxes_skin_chroma_proportionally():
    """H2 + H3 (Safety Note #2): In a B&W / monochrome reference, protected skin must desaturate
    proportionally with the frame instead of staying artificially orange."""
    rng = np.random.default_rng(11)
    h, w = 120, 160
    src = np.zeros((h, w, 3))
    src[..., 0] = rng.uniform(0.20, 0.85, (h, w))
    src[..., 1] = rng.normal(-0.04, 0.02, (h, w))
    src[..., 2] = rng.normal(0.05, 0.02, (h, w))
    smask = np.zeros((h, w), bool)
    smask[35:95, 50:110] = True
    src[smask, 0] = 0.62 + rng.normal(0, 0.02, smask.sum())
    src[smask, 1] = 0.055 + rng.normal(0, 0.004, smask.sum())
    src[smask, 2] = 0.055 + rng.normal(0, 0.004, smask.sum())
    src_img = _img(src, h, w)

    # Pure B&W reference
    bw = np.zeros((h, w, 3))
    bw[..., 0] = rng.uniform(0.12, 0.92, (h, w))
    bw_img = _img(bw, h, w)

    mean, cov = skin._robust_stats(cs.display709_to_oklab(src_img)[smask])
    sm = skin.SkinModel(mean, cov, [])
    gm = match.build_model(src_img, smask, sm, bw_img, None, separate=True, protect=True)
    assert gm.mono_relax > 0.9, gm.mono_relax
    out = lutmod.apply(match.bake_lut(gm), src_img)
    out_lab = cs.display709_to_oklab(out[smask])
    in_lab = cs.display709_to_oklab(src_img[smask])
    c_in = float(np.hypot(in_lab[:, 1], in_lab[:, 2]).mean())
    c_out = float(np.hypot(out_lab[:, 1], out_lab[:, 2]).mean())
    assert c_out < 0.35 * c_in, f"Monochrome skin stayed too saturated: {c_in:.4f} -> {c_out:.4f}"


def test_h2_swatch_only_tone_curve_is_smooth():
    """H2: swatch_only (5 flat blocks) must produce a smooth monotone L curve without staircase kinks."""
    rng = np.random.default_rng(19)
    src_L = rng.uniform(0.15, 0.88, 20000)
    # 5 discrete flat swatch L values
    tgt_L = np.repeat(np.array([0.18, 0.35, 0.55, 0.72, 0.86]), 2000)
    tgt_lab = np.column_stack([tgt_L, np.zeros_like(tgt_L), np.zeros_like(tgt_L)])
    intent = match.analyze_intent(tgt_lab, ref_kind="swatch_only")
    lx, ly = match._tone_curve(src_L, tgt_L, intent=intent)
    assert np.all(np.diff(ly) >= -1e-7)
    d2 = np.abs(np.diff(ly, 2)).max()
    assert d2 < 0.015, d2


def test_h3_multi_cluster_skin_protects_fair_and_dark_simultaneously():
    """H3: A frame with both fair (L=0.75) and deep dark (L=0.34) skin builds 2 tight clusters."""
    rng = np.random.default_rng(23)
    h, w = 120, 180
    lab = np.zeros((h, w, 3))
    lab[..., 0] = rng.uniform(0.25, 0.80, (h, w))
    lab[..., 1] = -0.05
    lab[..., 2] = 0.05
    # Left face: fair skin; Right face: deep dark skin
    lab[25:85, 20:70, 0] = 0.75 + rng.normal(0, 0.015, (60, 50))
    lab[25:85, 20:70, 1] = 0.042 + rng.normal(0, 0.004, (60, 50))
    lab[25:85, 20:70, 2] = 0.040 + rng.normal(0, 0.004, (60, 50))
    lab[25:85, 110:160, 0] = 0.34 + rng.normal(0, 0.015, (60, 50))
    lab[25:85, 110:160, 1] = 0.036 + rng.normal(0, 0.004, (60, 50))
    lab[25:85, 110:160, 2] = 0.034 + rng.normal(0, 0.004, (60, 50))
    img = _img(lab, h, w)
    faces = [skin.Face(10, 10, 70, 85, 0.99), skin.Face(100, 10, 70, 85, 0.99)]
    sm = skin.build_model(img, faces)
    assert sm is not None and len(sm.clusters) == 2
    # Both fair and dark skin have high membership, while mid-L green background stays 0
    m_fair = sm.membership(cs.display709_to_oklab(img[40:70, 30:60])).mean()
    m_dark = sm.membership(cs.display709_to_oklab(img[40:70, 120:150])).mean()
    m_bg = sm.membership(cs.display709_to_oklab(img[95:115, 75:105])).mean()
    assert m_fair > 0.7 and m_dark > 0.7 and m_bg < 0.05, (m_fair, m_dark, m_bg)


def test_h4_lut_regularization_eliminates_grey_ramp_reversals():
    """H4: Neutral grey ramp through a v4 baked LUT has zero luminance reversals."""
    rng = np.random.default_rng(31)
    src = rng.uniform(0.08, 0.92, (120, 160, 3))
    ra = ref.analyze(fixture("images (3).jpeg"))
    tgt, _ = ra.target()
    gm = match.build_model(src, np.zeros((120, 160), bool), None, tgt, None, False, False,
                           swatches=[s.rgb for s in ra.swatches], ref_kind=ra.kind)
    table = match.bake_lut(gm)
    ramp = np.linspace(0, 1, 256)[:, None] * np.ones((1, 3))
    ry = lutmod.apply(table, ramp) @ np.array([0.2126, 0.7152, 0.0722])
    assert int(np.sum(np.diff(ry) < -5e-4)) == 0


@pytest.mark.skipif(not WATERFALL.exists(), reason="Waterfall S-Log3 footage not present")
def test_real_waterfall_slog3_clean_and_smooth(tmp_out):
    frame = tmp_out / "wf.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "15.0", "-i", str(WATERFALL), "-frames:v", "1",
                    "-vf", "scale=1280:-2", str(frame)], check=True)
    req = {
        "source": {"framePath": str(frame), "colorSpace": {"log": "slog3", "gamut": "sgamut3cine"}},
        "reference": {"path": fixture("images (2).jpeg"), "kind": "auto"},
        "options": {"strength": 0.7, "separateSkin": True, "protectSkin": True},
        "output": {"dir": str(tmp_out), "name": "wf"},
    }
    recipe, _ = grade.run_match(req)
    table = lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"])
    ramp = np.linspace(0, 1, 256)[:, None] * np.ones((1, 3))
    ry = lutmod.apply(table, ramp) @ np.array([0.2126, 0.7152, 0.0722])
    assert int(np.sum(np.diff(ry) < -5e-4)) == 0


@pytest.mark.skipif(not ARRI_MOV.exists(), reason="ARRI Alexa LogC3 footage not present")
def test_real_arri_logc3_multi_race_skin(tmp_out):
    frame = tmp_out / "arri_4s.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "4.4", "-i", str(ARRI_MOV), "-frames:v", "1",
                    "-vf", "crop=iw*0.74:ih:iw*0.26:0,scale=1280:-2", str(frame)], check=True)
    req = {
        "source": {"framePath": str(frame), "colorSpace": {"log": "arri_logc3", "gamut": "awg3"}},
        "reference": {"path": fixture("images (2).jpeg"), "kind": "auto"},
        "options": {"strength": 0.7, "separateSkin": True, "protectSkin": True},
        "output": {"dir": str(tmp_out), "name": "arri"},
    }
    recipe, _ = grade.run_match(req)
    assert len(recipe["source"]["faces"]) >= 2
    assert recipe["layers"]["skinTweak"]["active"] is True

"""Tahap 3 / Opsi 3: Palette Card swatches as colour anchors + smooth (anti-banding) gamut mapping."""
import numpy as np
import pytest

from conftest import CLIP_DIR, fixture
from peniruwarna_engine import colorspace as cs, grade, match
from peniruwarna_engine import lut as lutmod
from peniruwarna_engine import reference as ref


# ------------------------------------------------------------------ smooth gamut mapping
def test_gamut_mapping_is_smooth_and_monotone():
    """Chroma sweep past the Rec.709 boundary: output chroma never decreases and has no jump."""
    for L, hue in [(0.55, 30), (0.7, 140), (0.45, 260), (0.85, 100), (0.3, 330)]:
        c = np.linspace(0, 0.4, 400)
        h = np.radians(hue)
        lab = np.column_stack([np.full_like(c, L), c * np.cos(h), c * np.sin(h)])
        out = cs.display709_to_oklab(match._to_display_in_gamut(lab))
        oc = np.hypot(out[:, 1], out[:, 2])
        assert np.all(np.diff(oc) > -1e-4), (L, hue)
        d2 = np.abs(np.diff(match._to_display_in_gamut(lab), 2, axis=0)).max()
        assert d2 < 1.5e-3, (L, hue, d2)            # no corner where chroma hits the boundary


def test_gamut_mapping_leaves_safe_colours_alone():
    rng = np.random.default_rng(2)
    rgb = rng.uniform(0.2, 0.8, (500, 3))
    rgb = 0.5 + (rgb - 0.5) * 0.5                   # low saturation, well inside the gamut
    lab = cs.display709_to_oklab(rgb)
    np.testing.assert_allclose(match._to_display_in_gamut(lab), rgb, atol=2e-3)


# ------------------------------------------------------------------ swatch anchors
def _swatch_dist(out_rgb, swatches, k=8):     # benchmark-style metric (kept for ad-hoc checks)
    lab = cs.display709_to_oklab(out_rgb.reshape(-1, 3))
    import cv2
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(lab.astype(np.float32), k, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
    sw = cs.display709_to_oklab(np.array([s.rgb for s in swatches]))
    return float(np.mean([np.linalg.norm(centers - s, axis=1).min() for s in sw]))


@pytest.mark.skipif(not (CLIP_DIR / "1.mp4").exists(), reason="Clip Film not present")
def test_swatch_anchors_pull_key_colours(tmp_out, monkeypatch):
    """Footage colours that sit near a key colour move closer to their nearest swatch; none is pushed away."""
    import subprocess
    frame = tmp_out / "clip1.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "3", "-i", str(CLIP_DIR / "1.mp4"), "-frames:v", "1",
                    "-vf", "scale=960:-2", str(frame)], check=True)
    img = ref.load_rgb(str(frame))
    mask = np.zeros(img.shape[:2], bool)
    amount_on = match.ANCHOR_AMOUNT
    gains = []
    for ref_name in ["images.jpeg", "images (1).jpeg", "images (2).jpeg", "images (3).jpeg"]:
        ra = ref.analyze(fixture(ref_name))
        assert ra.kind == "palette_card" and ra.swatches
        tgt, _ = ra.target()

        def graded(amount):
            monkeypatch.setattr(match, "ANCHOR_AMOUNT", amount)
            m = match.build_model(img, mask, None, tgt, None, False, False, swatches=[s.rgb for s in ra.swatches])
            return cs.display709_to_oklab(lutmod.apply(match.bake_lut(m), img).reshape(-1, 3))

        sws = cs.display709_to_oklab(np.array([s.rgb for s in ra.swatches]))
        nearest = lambda x: np.linalg.norm(x[:, None] - sws[None], axis=-1).min(axis=1)   # noqa: E731
        d_off, d_on = nearest(graded(0.0)), nearest(graded(amount_on))
        near = d_off < 0.08                                   # pixels that belong to some key colour
        assert near.mean() > 0.3, ref_name
        assert np.mean(d_on[near] - d_off[near] > 0.01) < 0.01, ref_name     # nobody pushed away
        gains.append(d_off[near].mean() - d_on[near].mean())
    assert min(gains) > 0.0005 and np.mean(gains) > 0.005, gains    # off->on, nearest-swatch distance


def test_anchor_does_not_paint_neutrals():
    """A grey wall must not jump to a saturated swatch just because it is the nearest key colour."""
    rng = np.random.default_rng(0)
    h, w = 80, 120
    lab = np.zeros((h, w, 3))
    lab[..., 0] = rng.uniform(0.4, 0.7, (h, w))
    lab[..., 1:] = rng.normal(0, 0.004, (h, w, 2))
    img = np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)
    swatch = [tuple(cs.oklab_to_display709(np.array([[0.55, 0.12, 0.05]]))[0])]
    m = match.build_model(img, np.zeros((h, w), bool), None, img.reshape(-1, 3), None, False, False,
                          swatches=swatch)
    out = cs.display709_to_oklab(lutmod.apply(match.bake_lut(m), img).reshape(-1, 3))
    assert np.hypot(out[:, 1], out[:, 2]).mean() < 0.02

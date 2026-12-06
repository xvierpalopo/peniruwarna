"""Highlight neutrality regression: warm reference on green foliage must not turn a white sky pink."""
import numpy as np
import pytest

from conftest import fixture, save_png
from peniruwarna_engine import colorspace as cs, grade, match
from peniruwarna_engine import lut as lutmod


@pytest.fixture(scope="module")
def foliage(tmp_path_factory):
    """Green foliage with a bright, almost neutral sky band on top (like the S-Log3 forest clip)."""
    rng = np.random.default_rng(7)
    h, w = 240, 360
    lab = np.zeros((h, w, 3))
    lab[..., 0] = rng.uniform(0.25, 0.70, (h, w))
    lab[..., 1] = rng.normal(-0.07, 0.02, (h, w))     # green
    lab[..., 2] = rng.normal(0.07, 0.02, (h, w))      # yellow-green
    sky = (slice(0, 50), slice(None))
    lab[sky + (0,)] = rng.uniform(0.95, 0.99, (50, w))
    lab[sky + (1,)] = -0.004
    lab[sky + (2,)] = 0.006
    img = np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)
    d = tmp_path_factory.mktemp("foliage")
    return img, save_png(d / "foliage.png", img), sky


def _graded(img, path, out):
    req = {"source": {"framePath": path, "colorSpace": {"log": "rec709", "gamut": "rec709"}},
           "reference": {"path": fixture("images (2).jpeg")},    # very warm reference
           "options": {"strength": 1.0, "separateSkin": False, "protectSkin": False},
           "output": {"dir": str(out), "name": "hl"}}
    recipe, _ = grade.run_match(req)
    src = np.asarray(img)
    bal = np.clip(src * 2.0 ** np.array(recipe["layers"]["preBalance"]["channelStops"]), 0, 1)
    return recipe, bal, lutmod.apply(lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"]), bal)


def test_bright_neutral_sky_stays_neutral(foliage, tmp_out):
    img, path, sky = foliage
    _, _, out = _graded(img, path, tmp_out)
    lab = cs.display709_to_oklab(out[sky].reshape(-1, 3))
    chroma = np.hypot(lab[:, 1].mean(), lab[:, 2].mean())
    assert chroma < 0.02, "sky tinted: chroma %.4f" % chroma


def test_foliage_still_takes_the_look(foliage, tmp_out):
    img, path, sky = foliage
    _, bal, out = _graded(img, path, tmp_out)
    body = (slice(60, None), slice(None))
    a_in = cs.display709_to_oklab(bal[body].reshape(-1, 3))[:, 1].mean()
    a_out = cs.display709_to_oklab(out[body].reshape(-1, 3))[:, 1].mean()
    assert a_out - a_in > 0.02, "highlight protection must not flatten the whole grade"


def test_prebalance_does_not_clip_highlights(foliage):
    img, _, _ = foliage
    tgt = np.full((1000, 3), 0.75)                                  # much brighter target -> wants +exposure
    pb = match.compute_prebalance(img, np.zeros(img.shape[:2], bool), tgt)
    clipped_before = np.mean(img.max(axis=-1) >= 0.999)
    clipped_after = np.mean(pb.apply(img).max(axis=-1) >= 0.999)
    assert clipped_after <= clipped_before + 0.005


def test_wb_clamp_keeps_correction_direction():
    grey = np.full((40, 40, 3), 0.5)
    cast = cs.rec709_oetf(cs.rec709_inverse_oetf(grey) * np.array([1.3, 1.0, 0.45]))   # huge warm cast on two channels
    pb = match.compute_prebalance(cast, np.zeros((40, 40), bool), grey.reshape(-1, 3))
    g = np.array(pb.wb_gains)
    assert g.max() <= 1.33 + 1e-9 and g.min() >= 0.75 - 1e-9
    raw = 1.0 / np.array([1.3, 1.0, 0.45])
    raw = raw / raw[1]
    # Scaled, not per-channel clipped: deviations stay proportional to the raw estimate.
    dev, raw_dev = g - 1, raw - 1
    nz = np.abs(raw_dev) > 1e-6
    ratios = dev[nz] / raw_dev[nz]
    assert np.allclose(ratios, ratios[0], atol=1e-6)


def test_white_balance_keeps_neutral_highlights_neutral():
    """Yellow-green bark fools the WB estimate; the bright neutral sky must veto a big blue gain."""
    rng = np.random.default_rng(11)
    lab = np.zeros((200, 300, 3))
    lab[..., 0] = rng.uniform(0.35, 0.65, (200, 300))
    lab[..., 1] = -0.012 + rng.normal(0, 0.004, (200, 300))   # bark: low-chroma yellow-green
    lab[..., 2] = 0.034 + rng.normal(0, 0.004, (200, 300))
    lab[:40, :, 0] = 0.93
    lab[:40, :, 1:] = 0.0                                       # neutral sky
    img = np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(200, 300, 3)
    pb = match.compute_prebalance(img, np.zeros(img.shape[:2], bool), img.reshape(-1, 3))
    sky = cs.display709_to_oklab(pb.apply(img)[:40].reshape(-1, 3))
    assert np.hypot(sky[:, 1].mean(), sky[:, 2].mean()) < 0.02, pb.wb_gains

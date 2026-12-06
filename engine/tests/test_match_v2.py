"""Tahap 3 / Opsi 2: hue-specific distribution transfer, split-toning, skin-safe Pre-Balance, smooth LUT."""
import time

import numpy as np
import pytest

from conftest import CLIP_DIR, fixture, save_png
from peniruwarna_engine import colorspace as cs, grade, match
from peniruwarna_engine import lut as lutmod


def _img(lab, h, w):
    return np.clip(cs.oklab_to_display709(lab.reshape(-1, 3)), 0, 1).reshape(h, w, 3)


def _hue(lab):
    return float(np.degrees(np.arctan2(lab[..., 2].mean(), lab[..., 1].mean())))


def _hue_dist(a, b):
    return abs((a - b + 180) % 360 - 180)


def _apply_model(model, img):
    return lutmod.apply(match.bake_lut(model), img)


# ------------------------------------------------------------------ hue-specific transfer
def test_two_hue_families_map_to_their_own_target_hues():
    """Green foliage -> teal and red object -> orange at the same time (a global map cannot do both)."""
    rng = np.random.default_rng(1)
    h, w = 120, 200
    src = np.zeros((h, w, 3))
    src[..., 0] = rng.uniform(0.35, 0.75, (h, w))
    src[:, :140, 1], src[:, :140, 2] = rng.normal(-0.09, 0.01, (h, 140)), rng.normal(0.08, 0.01, (h, 140))   # green
    src[:, 140:, 1], src[:, 140:, 2] = rng.normal(0.14, 0.01, (h, 60)), rng.normal(0.05, 0.01, (h, 60))      # red
    tgt = np.zeros((h, w, 3))
    tgt[..., 0] = rng.uniform(0.35, 0.75, (h, w))
    tgt[:, :140, 1], tgt[:, :140, 2] = rng.normal(-0.08, 0.01, (h, 140)), rng.normal(-0.03, 0.01, (h, 140))  # teal
    tgt[:, 140:, 1], tgt[:, 140:, 2] = rng.normal(0.07, 0.01, (h, 60)), rng.normal(0.12, 0.01, (h, 60))      # orange
    s_img, t_img = _img(src, h, w), _img(tgt, h, w)
    model = match.build_model(s_img, np.zeros((h, w), bool), None, t_img, None, False, False)
    out = cs.display709_to_oklab(_apply_model(model, s_img).reshape(-1, 3)).reshape(h, w, 3)
    tl = cs.display709_to_oklab(t_img.reshape(-1, 3)).reshape(h, w, 3)
    for sl in (slice(0, 140), slice(140, None)):          # v1: 16-18 deg off, a/b distance 0.023 / 0.051
        o, t = out[:, sl].reshape(-1, 3), tl[:, sl].reshape(-1, 3)
        assert _hue_dist(_hue(o), _hue(t)) < 10, (_hue(o), _hue(t))
        assert np.linalg.norm(o[:, 1:].mean(0) - t[:, 1:].mean(0)) < 0.02


# ------------------------------------------------------------------ split toning
@pytest.fixture(scope="module")
def split_case():
    rng = np.random.default_rng(4)
    h, w = 160, 240
    src = np.zeros((h, w, 3))
    src[..., 0] = np.tile(np.linspace(0.15, 0.85, w), (h, 1)) + rng.normal(0, 0.01, (h, w))
    src[..., 1:] = rng.normal(0, 0.006, (h, w, 2))
    src[:30, :, 0], src[:30, :, 1:] = 0.96, 0.0                                   # neutral bright sky
    tgt = np.zeros((h, w, 3))
    tgt[..., 0] = np.tile(np.linspace(0.12, 0.9, w), (h, 1))
    shadow = tgt[..., 0] < 0.45
    tgt[..., 1] = np.where(shadow, -0.035, 0.004)                                  # teal shadows,
    tgt[..., 2] = np.where(shadow, -0.025, 0.028)                                  # warm cream highlights
    return _img(src, h, w), _img(tgt, h, w)


def test_split_toning_shadows_teal_highlights_warm(split_case):
    s_img, t_img = split_case
    h, w = s_img.shape[:2]
    model = match.build_model(s_img, np.zeros((h, w), bool), None, t_img, None, False, False)
    out = cs.display709_to_oklab(_apply_model(model, s_img).reshape(-1, 3)).reshape(h, w, 3)
    body = out[40:]
    dark = body[body[..., 0] < np.quantile(body[..., 0], 0.25)]
    bright = body[body[..., 0] > np.quantile(body[..., 0], 0.8)]
    a, b = dark[:, 1].mean(), dark[:, 2].mean()
    assert 180 <= np.degrees(np.arctan2(b, a)) % 360 <= 250 and np.hypot(a, b) > 0.015, dark.mean(0)   # teal
    assert bright[:, 2].mean() > 0.008, bright.mean(0)    # warm (capped at 0.012 to keep skies clean)


def test_split_toning_keeps_sky_clean(split_case):
    s_img, t_img = split_case
    h, w = s_img.shape[:2]
    model = match.build_model(s_img, np.zeros((h, w), bool), None, t_img, None, False, False)
    sky = cs.display709_to_oklab(_apply_model(model, s_img[:30]).reshape(-1, 3))
    a, b = sky[:, 1].mean(), sky[:, 2].mean()
    assert np.hypot(a, b) < 0.02, (a, b)
    assert not (a > 0.004 and b < a), "sky must not turn pink/magenta"


# ------------------------------------------------------------------ skin-safe Pre-Balance
def test_prebalance_respects_skin_when_protected():
    """Magenta-lit portrait: WB may correct the room, but must not drag skin hue far (clip4: 14 deg)."""
    rng = np.random.default_rng(9)
    h, w = 120, 160
    lab = np.zeros((h, w, 3))
    lab[..., 0] = rng.uniform(0.3, 0.7, (h, w))
    lab[..., 1], lab[..., 2] = 0.025 + rng.normal(0, 0.004, (h, w)), -0.01 + rng.normal(0, 0.004, (h, w))
    skin = np.zeros((h, w), bool)
    skin[30:90, 50:110] = True
    lab[skin, 0], lab[skin, 1], lab[skin, 2] = 0.62, 0.06, 0.015                    # pinkish skin (hue ~14)
    img = _img(lab, h, w)
    tgt = np.full((2000, 3), 0.45)
    hue_in = _hue(cs.display709_to_oklab(img[skin]))
    free = match.compute_prebalance(img, skin, tgt, protect_skin=False)
    safe = match.compute_prebalance(img, skin, tgt, protect_skin=True)
    shift_free = _hue_dist(_hue(cs.display709_to_oklab(free.apply(img)[skin])), hue_in)
    shift_safe = _hue_dist(_hue(cs.display709_to_oklab(safe.apply(img)[skin])), hue_in)
    assert shift_free > 6, shift_free            # the scene really does ask for a big correction
    assert shift_safe <= match.SKIN_WB_MAX_DEG + 0.5, shift_safe


# ------------------------------------------------------------------ smoothness + speed (real footage)
def _clip_frame(tmp_out, name="1.mp4", t=3):
    import subprocess
    frame = tmp_out / ("f_%s.png" % name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(CLIP_DIR / name), "-frames:v", "1",
                    "-vf", "scale=960:-2", str(frame)], check=True)
    return str(frame)


def _req(frame, ref, out, strength=1.0):
    return {"source": {"framePath": frame, "colorSpace": {"log": "rec709", "gamut": "rec709"}},
            "reference": {"path": ref}, "options": {"strength": strength, "separateSkin": True, "protectSkin": True},
            "output": {"dir": str(out), "name": "v2"}}


@pytest.mark.skipif(not (CLIP_DIR / "1.mp4").exists(), reason="Clip Film not present")
@pytest.mark.parametrize("ref_name", ["images (2).jpeg", "images (3).jpeg", "images (6).jpeg"])
def test_lut_has_no_steep_jumps_on_real_footage(tmp_out, ref_name):
    """v1: node-to-node slope up to 16x and 50 % of footage pixels in cells steeper than 4x (banding risk).
    The remaining steep nodes sit in extreme gamut corners (pure yellow at full L) that footage never hits."""
    from peniruwarna_engine import reference as ref
    frame = _clip_frame(tmp_out)
    recipe, _ = grade.run_match(_req(frame, fixture(ref_name), tmp_out))
    table = lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"])
    n = 33
    t = table.reshape(n, n, n, 3)
    slopes = [np.abs(np.diff(t, axis=ax)) * (n - 1) for ax in range(3)]
    assert max(s.max() for s in slopes) < 10.0
    img = np.clip(ref.load_rgb(frame) * 2.0 ** np.array(recipe["layers"]["preBalance"]["channelStops"]), 0, 1)
    i = np.clip(np.floor(img.reshape(-1, 3) * (n - 1)).astype(int), 0, n - 2)
    node = np.zeros((n, n, n))
    for ax, s in enumerate(slopes):
        pad = [(0, 0)] * 4
        pad[ax] = (0, 1)
        node = np.maximum(node, np.pad(s, pad, mode="edge").max(axis=-1))
    cell = node[i[:, 2], i[:, 1], i[:, 0]]
    # v1 on this frame: max 15.5 / 20.1 / 10.8, cells >4x 7.3 / 9.1 / 49 %, p99 5.3 / 7.7 / 7.3 (all fail)
    assert np.mean(cell > 4) < 0.05 and np.percentile(cell, 99) < 6.5, (np.mean(cell > 4), np.percentile(cell, 99))


@pytest.mark.skipif(not (CLIP_DIR / "1.mp4").exists(), reason="Clip Film not present")
def test_match_stays_fast(tmp_out):
    frame = _clip_frame(tmp_out)
    grade.run_match(_req(frame, fixture("images (4).jpeg"), tmp_out))       # warm-up (face model load)
    t0 = time.perf_counter()
    grade.run_match(_req(frame, fixture("images (1).jpeg"), tmp_out))
    assert time.perf_counter() - t0 < 10.0

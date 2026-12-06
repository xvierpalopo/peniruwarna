"""Separate facial skin & surroundings / Protect skin tones / multi-tone detection."""
import numpy as np
import pytest

from conftest import CLIP_DIR, fixture, save_png
from peniruwarna_engine import colorspace as cs
from peniruwarna_engine import grade, reference as ref, skin
from peniruwarna_engine import lut as lutmod


def _circ_mean_deg(lab):
    return np.degrees(np.arctan2(lab[:, 2].mean(), lab[:, 1].mean()))


def _hue_shift(lab_a, lab_b):
    d = _circ_mean_deg(lab_b) - _circ_mean_deg(lab_a)
    return abs((d + 180) % 360 - 180)


def _shift_ab(img, mask, da, db):
    lab = cs.display709_to_oklab(img.reshape(-1, 3))
    m = mask.reshape(-1)
    lab[m, 1] += da
    lab[m, 2] += db
    return np.clip(cs.oklab_to_display709(lab), 0, 1).reshape(img.shape)


@pytest.fixture(scope="module")
def portrait(tmp_path_factory):
    d = tmp_path_factory.mktemp("skin")
    img = ref.analyze(fixture("images (2).jpeg")).scene_pixels_2d().copy()
    model = skin.build_model(img)
    mask = skin.skin_mask(img, model)
    return {"dir": d, "img": img, "path": save_png(d / "src.png", img), "mask": mask}


def _run(portrait, ref_path, separate, protect, out):
    req = {"source": {"framePath": portrait["path"], "colorSpace": {"log": "rec709", "gamut": "rec709"}},
           "reference": {"path": ref_path, "kind": "film_still"},
           "options": {"strength": 1.0, "separateSkin": separate, "protectSkin": protect},
           "output": {"dir": str(out), "name": "s"}}
    recipe, warnings = grade.run_match(req)
    table = lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"])
    src = ref.load_rgb(portrait["path"])
    bal = np.clip(src * 2.0 ** np.array(recipe["layers"]["preBalance"]["channelStops"]), 0, 1)
    graded = lutmod.apply(table, bal)
    m = portrait["mask"].reshape(-1)
    lab_in = cs.display709_to_oklab(bal.reshape(-1, 3))
    lab_out = cs.display709_to_oklab(graded.reshape(-1, 3))
    colourful_bg = (~m) & (np.hypot(lab_in[:, 1], lab_in[:, 2]) > 0.03)
    return {"skin": _hue_shift(lab_in[m], lab_out[m]),
            "bg": _hue_shift(lab_in[colourful_bg], lab_out[colourful_bg]),
            "recipe": recipe, "warnings": warnings}


@pytest.fixture(scope="module")
def teal_reference(portrait):
    """Extreme background-style teal/blue shift applied to the WHOLE frame."""
    img = portrait["img"]
    return save_png(portrait["dir"] / "teal.png", _shift_ab(img, np.ones(img.shape[:2], bool), -0.12, -0.10))


@pytest.fixture(scope="module")
def teal_bg_reference(portrait):
    """Teal shift on surroundings only; skin left exactly as in the source."""
    return save_png(portrait["dir"] / "teal_bg.png", _shift_ab(portrait["img"], ~portrait["mask"], -0.12, -0.10))


def test_skin_mask_found_on_portrait(portrait):
    assert 0.1 < portrait["mask"].mean() < 0.6


def test_without_protection_skin_follows_extreme_shift(portrait, teal_reference, tmp_out):
    r = _run(portrait, teal_reference, separate=False, protect=False, out=tmp_out)
    assert r["skin"] > 25, r["skin"]
    assert r["bg"] > 25


def test_protect_skin_keeps_hue_under_extreme_shift(portrait, teal_reference, tmp_out):
    r = _run(portrait, teal_reference, separate=False, protect=True, out=tmp_out)
    assert r["skin"] < 6, r["skin"]
    assert r["bg"] > 25, "protection must stay selective: background still matches"
    assert r["recipe"]["layers"]["skinTweak"]["active"] is True


def test_separate_skin_matches_skin_to_skin(portrait, teal_bg_reference, tmp_out):
    sep = _run(portrait, teal_bg_reference, separate=True, protect=False, out=tmp_out)
    joint = _run(portrait, teal_bg_reference, separate=False, protect=False, out=tmp_out)
    assert sep["skin"] < 8, sep["skin"]
    assert sep["bg"] > 20, sep["bg"]
    assert joint["skin"] > sep["skin"] * 2 and joint["skin"] > 8, (joint["skin"], sep["skin"])


def test_no_face_warns_and_disables(tmp_out):
    colors = np.tile(np.linspace(0, 1, 200)[None, :, None], (120, 1, 3)) * np.array([1.0, 0.8, 0.6])
    p = save_png(tmp_out / "noface.png", colors)
    req = {"source": {"framePath": p, "colorSpace": {"log": "rec709", "gamut": "rec709"}},
           "reference": {"path": fixture("images (5).jpeg")},
           "options": {"strength": 0.7, "separateSkin": True, "protectSkin": True},
           "output": {"dir": str(tmp_out), "name": "nf"}}
    recipe, warnings = grade.run_match(req)
    assert any(w["code"] == "NO_FACE_DETECTED" for w in warnings)
    assert recipe["layers"]["skinTweak"]["active"] is False


@pytest.mark.parametrize("name,linear_scale", [
    ("images (6).jpeg", 1.0),    # light skin
    ("images (2).jpeg", 1.0),    # medium / sawo matang
    ("images (2).jpeg", 0.15),   # same face rendered as deep / dark skin
    ("images.jpeg", 1.0),        # weathered skin in a desaturated teal look
])
def test_multi_tone_face_skin(name, linear_scale):
    img = ref.analyze(fixture(name)).scene_pixels_2d()
    img = cs.rec709_oetf(cs.rec709_inverse_oetf(img) * linear_scale)
    model = skin.build_model(img)
    assert model is not None, name
    f = model.faces[0]
    cx, cy = int(f.x + f.w / 2), int(f.y + 0.65 * f.h)
    center = skin.skin_mask(img, model)[cy - int(0.1 * f.h):cy + int(0.1 * f.h), cx - int(0.15 * f.w):cx + int(0.15 * f.w)]
    assert center.mean() > 0.5, (name, linear_scale, center.mean())


@pytest.mark.skipif(not (CLIP_DIR / "1.mp4").exists(), reason="Clip Film not present")
def test_skin_coloured_table_is_not_skin(tmp_out):
    """Clip 1: warm wooden table has skin-like colour but is far from the face."""
    import subprocess
    frame = tmp_out / "clip1.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "3", "-i", str(CLIP_DIR / "1.mp4"), "-frames:v", "1",
                    "-vf", "scale=960:-2", str(frame)], check=True)
    img = ref.load_rgb(str(frame))
    model = skin.build_model(img)
    H, W = img.shape[:2]
    table = (slice(int(0.80 * H), H), slice(0, int(0.35 * W)))
    lab = cs.display709_to_oklab(img[table])
    assert (model.membership(lab) > 0.5).mean() > 0.5, "precondition: table colour resembles skin"
    assert skin.skin_mask(img, model)[table].mean() < 0.12

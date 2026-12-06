import numpy as np
import pytest

from conftest import CLIP_DIR, fixture, save_png
from peniruwarna_engine import colorspace as cs
from peniruwarna_engine import grade, match, reference as ref, skin
from peniruwarna_engine import lut as lutmod


def _req(src, refp, out_dir, log="rec709", gamut="rec709", strength=1.0, separate=False, protect=False, kind="auto"):
    return {"source": {"framePath": src, "colorSpace": {"log": log, "gamut": gamut}},
            "reference": {"path": refp, "kind": kind},
            "options": {"strength": strength, "separateSkin": separate, "protectSkin": protect},
            "output": {"dir": str(out_dir), "name": "t"}}


@pytest.fixture(scope="module")
def woman_scene(tmp_path_factory):
    """Medium (sawo matang) skin tone portrait, scene crop of a palette card."""
    a = ref.analyze(fixture("images (2).jpeg"))
    d = tmp_path_factory.mktemp("src")
    return a.scene_pixels_2d().copy(), save_png(d / "woman.png", a.scene_pixels_2d())


# ---------------------------------------------------------------- LUT format
def test_cube_33_valid_and_clamped(tmp_out, woman_scene):
    recipe, _ = grade.run_match(_req(woman_scene[1], fixture("images.jpeg"), tmp_out))
    path = recipe["layers"]["filmMatch"]["lutPath"]
    text = open(path, encoding="ascii").read().splitlines()
    assert text[1] == "LUT_3D_SIZE 33"
    assert "DOMAIN_MIN 0.0 0.0 0.0" in text and "DOMAIN_MAX 1.0 1.0 1.0" in text
    t = lutmod.read_cube(path)
    assert t.shape == (33 ** 3, 3)
    assert np.isfinite(t).all() and t.min() >= 0.0 and t.max() <= 1.0
    assert recipe["lutStats"]["nanCount"] == 0
    assert recipe["lutStats"]["clippedFraction"] < 0.05     # no extreme clipping
    # Smoothness: neighbouring grid nodes never jump by more than 0.25.
    g = t.reshape(33, 33, 33, 3)
    for ax in range(3):
        assert np.abs(np.diff(g, axis=ax)).max() < 0.25


def test_cube_order_red_fastest(tmp_out):
    p = str(tmp_out / "id.cube")
    lutmod.write_cube(p, lutmod.grid(5))
    t = lutmod.read_cube(p)
    np.testing.assert_allclose(t[1], [0.25, 0, 0])
    np.testing.assert_allclose(t[5], [0, 0.25, 0])
    np.testing.assert_allclose(t[25], [0, 0, 0.25])
    rgb = np.random.default_rng(0).random((50, 3))
    np.testing.assert_allclose(lutmod.apply(t, rgb), rgb, atol=1e-9)


def test_self_match_is_near_identity(tmp_out, woman_scene):
    img, path = woman_scene
    recipe, _ = grade.run_match(_req(path, path, tmp_out))
    t = lutmod.read_cube(recipe["layers"]["filmMatch"]["lutPath"])
    src = img.reshape(-1, 3)[::7]
    bal = np.clip(src * 2.0 ** np.array(recipe["layers"]["preBalance"]["channelStops"]), 0, 1)
    assert np.abs(lutmod.apply(t, bal) - bal).mean() < 0.03


def test_slog3_cst_lut_written(tmp_out, woman_scene):
    img, _ = woman_scene
    # Encode the portrait as if shot S-Log3 / S-Gamut3.Cine.
    lin709 = cs.rec709_inverse_oetf(img)
    lin_sg = lin709 @ cs.gamut_matrix("rec709", "sgamut3cine").T
    slog = cs.slog3_encode(np.maximum(lin_sg, 0))
    p = save_png(tmp_out / "slog.png", slog)
    recipe, _ = grade.run_match(_req(p, fixture("images (3).jpeg"), tmp_out, "slog3", "sgamut3cine"))
    cst = recipe["layers"]["cstIn"]
    assert cst["identity"] is False
    t = lutmod.read_cube(cst["lutPath"])
    assert t.shape == (65 ** 3, 3) and np.isfinite(t).all()   # CST LUT is 65^3 since Tahap 3 and 0 <= t.min() and t.max() <= 1
    # The CST LUT brings the log image back close to the original display image.
    back = lutmod.apply(t, slog)
    assert np.abs(back - img).mean() < 0.05
    assert len(recipe["source"]["faces"]) == 1  # faces found after CST, not on flat log
    from peniruwarna_engine import aepreset
    np.testing.assert_allclose(aepreset.read_clut(open(cst["presetPath"], "rb").read()), t, atol=2e-5)


def test_rec709_source_has_no_cst_lut(tmp_out, woman_scene):
    recipe, _ = grade.run_match(_req(woman_scene[1], fixture("images (5).jpeg"), tmp_out))
    assert recipe["layers"]["cstIn"] == {"identity": True, "lutPath": None, "presetPath": None,
                                         "from": {"log": "rec709", "gamut": "rec709"}, "to": "rec709"}


def test_strength_maps_to_opacity(tmp_out, woman_scene):
    recipe, _ = grade.run_match(_req(woman_scene[1], fixture("images.jpeg"), tmp_out, strength=0.7))
    assert recipe["layers"]["filmMatch"]["opacity"] == 70.0
    assert recipe["layers"]["filmTexture"]["enabled"] is False


def test_dlogm_warns_approximate(tmp_out, woman_scene):
    _, w = grade.run_match(_req(woman_scene[1], fixture("images.jpeg"), tmp_out, "dlogm", "dgamut"))
    assert any(x["code"] == "APPROXIMATE_CURVE" for x in w)


def test_prebalance_neutralises_cast():
    rng = np.random.default_rng(3)
    grey = np.full((60, 60, 3), 0.5) + rng.normal(0, 0.01, (60, 60, 3))
    warm = cs.rec709_oetf(cs.rec709_inverse_oetf(grey) * np.array([1.25, 1.0, 0.8]))
    pb = match.compute_prebalance(warm, np.zeros((60, 60), bool), grey.reshape(-1, 3))
    out = pb.apply(warm)
    lab = cs.display709_to_oklab(out.reshape(-1, 3)).mean(axis=0)
    lab_in = cs.display709_to_oklab(warm.reshape(-1, 3)).mean(axis=0)
    assert np.hypot(lab[1], lab[2]) < 0.5 * np.hypot(lab_in[1], lab_in[2])


@pytest.mark.skipif(not (CLIP_DIR / "1.mp4").exists(), reason="Clip Film not present")
def test_clip_frame_end_to_end(tmp_out):
    import subprocess
    frame = tmp_out / "clip1.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "3", "-i", str(CLIP_DIR / "1.mp4"), "-frames:v", "1",
                    str(frame)], check=True)
    recipe, _ = grade.run_match(_req(str(frame), fixture("images (1).jpeg"), tmp_out, strength=0.7,
                                     separate=True, protect=True))
    assert recipe["source"]["size"][0] == grade.ANALYSIS_MAX_SIDE
    assert len(recipe["source"]["faces"]) == 1
    assert recipe["lutStats"]["nanCount"] == 0


def _slog_clip():
    from conftest import SLOG_DIR
    clips = sorted(SLOG_DIR.glob("*.MP4")) if SLOG_DIR.exists() else []
    return clips[0] if clips else None


@pytest.mark.skipif(_slog_clip() is None, reason="REAL SLOG footage not present")
def test_real_sony_slog3_frame(tmp_out):
    """Sony A7S III XAVC HS PP8 (S-Log3 / S-Gamut3.Cine, full range)."""
    import subprocess
    frame = tmp_out / "slog.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "2", "-i", str(_slog_clip()), "-frames:v", "1",
                    "-vf", "scale=960:-2", str(frame)], check=True)
    log = ref.load_rgb(str(frame))
    assert 0.25 < np.median(log) < 0.32            # flat S-Log3 picture
    disp = cs.cst_to_rec709(log, "slog3", "sgamut3cine")
    assert np.percentile(disp, 99) > 0.9 and np.percentile(disp, 1) < 0.05  # contrast restored
    recipe, _ = grade.run_match(_req(str(frame), fixture("images (2).jpeg"), tmp_out, "slog3", "sgamut3cine",
                                     strength=0.7, separate=True, protect=True))
    assert recipe["layers"]["cstIn"]["identity"] is False
    assert recipe["lutStats"]["nanCount"] == 0 and recipe["lutStats"]["clippedFraction"] < 0.05

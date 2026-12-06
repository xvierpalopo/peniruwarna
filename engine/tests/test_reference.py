import numpy as np
import pytest

from conftest import FILM_STILLS, PALETTE_CARDS, fixture, save_png
from peniruwarna_engine import reference as ref

EXPECTED_SWATCHES = {"images.jpeg": 10, "images (1).jpeg": 9, "images (2).jpeg": 10, "images (3).jpeg": 10}


def _white_frac(rgb):
    return float(ref.white_mask(rgb).mean())


@pytest.mark.parametrize("name", PALETTE_CARDS)
def test_palette_cards_detected(name):
    a = ref.analyze(fixture(name))
    assert a.detected_kind == "palette_card", name
    assert a.kind == "palette_card"
    assert a.confidence >= 0.6


@pytest.mark.parametrize("name", FILM_STILLS)
def test_film_stills_detected(name):
    a = ref.analyze(fixture(name))
    assert a.detected_kind == "film_still", name
    h, w = a.image.shape[:2]
    assert a.scene_rect == (0, 0, w, h)
    assert a.strip_rect is None


@pytest.mark.parametrize("name", PALETTE_CARDS)
def test_palette_card_scene_has_no_white_border_leak(name):
    a = ref.analyze(fixture(name))
    x, y, w, h = a.scene_rect
    H, W = a.image.shape[:2]
    assert 0.5 * H < h < 0.85 * H
    scene = a.scene_pixels_2d()
    # Every edge line of the crop must be scene content, not border/separator.
    for edge in (scene[0], scene[-1], scene[:, 0], scene[:, -1]):
        assert _white_frac(edge) < 0.25, name
    # Separator must lie between scene and strip.
    sx, sy, sw, sh = a.strip_rect
    assert sy >= y + h
    # The crop's white share must not exceed the raw scene's (no border rows/cols kept).
    inner = a.image[y + 3:y + h - 3, x + 3:x + w - 3]
    assert _white_frac(scene) <= _white_frac(inner) + 0.01


@pytest.mark.parametrize("name", PALETTE_CARDS)
def test_palette_card_swatches(name):
    a = ref.analyze(fixture(name))
    assert len(a.swatches) == EXPECTED_SWATCHES[name]
    for s in a.swatches:
        rgb = np.array(s.rgb)
        assert not (rgb.min() > 0.93 and np.ptp(rgb) < 0.05), "white separator leaked into swatch"
    assert abs(sum(s.weight for s in a.swatches) - 1.0) < 1e-6


def test_swatch_only_from_cropped_strip(tmp_out):
    card = ref.analyze(fixture("images (2).jpeg"))
    sx, sy, sw, sh = card.strip_rect
    path = save_png(tmp_out / "strip.png", card.image[sy:sy + sh, sx:sx + sw])
    a = ref.analyze(path)
    assert a.detected_kind == "swatch_only"
    assert len(a.swatches) == EXPECTED_SWATCHES["images (2).jpeg"]


def test_swatch_only_adjacent_blocks_without_gaps(tmp_out):
    colors = [(0.8, 0.2, 0.2), (0.2, 0.6, 0.3), (0.1, 0.2, 0.7), (0.9, 0.8, 0.3), (0.3, 0.3, 0.3)]
    img = np.concatenate([np.tile(np.array(c), (120, 80, 1)) for c in colors], axis=1)
    a = ref.analyze(save_png(tmp_out / "grid.png", img))
    assert a.detected_kind == "swatch_only"
    assert len(a.swatches) == 5
    np.testing.assert_allclose(a.swatches[0].rgb, colors[0], atol=0.01)


def test_manual_override_forces_full_frame():
    a = ref.analyze(fixture("images (2).jpeg"), kind="film_still")
    assert a.kind == "film_still" and a.detected_kind == "palette_card"
    h, w = a.image.shape[:2]
    assert a.scene_rect == (0, 0, w, h)


def test_target_samples_respect_kind():
    still = ref.analyze(fixture("images (5).jpeg"))
    assert still.target_samples().shape[1] == 3
    card = ref.analyze(fixture("images (2).jpeg"))
    s = card.target_samples()
    assert np.isfinite(s).all() and 0 <= s.min() and s.max() <= 1


def test_bad_path_raises():
    with pytest.raises(ref.EngineError) as e:
        ref.analyze("/nope/missing.png")
    assert e.value.code == "FILE_NOT_FOUND"

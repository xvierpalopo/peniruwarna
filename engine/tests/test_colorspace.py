import numpy as np
import pytest

from peniruwarna_engine import colorspace as cs


@pytest.mark.parametrize("log_id", [l for l in cs.LOG_CURVES if l != "rec709"])
def test_log_curve_round_trip(log_id):
    lin = np.array([0.0, 0.001, 0.01, 0.05, 0.18, 0.5, 1.0, 4.0])
    curve = cs.LOG_CURVES[log_id]
    back = curve.decode(curve.encode(lin))
    np.testing.assert_allclose(back, lin, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("log_id,expected", [
    ("slog3", 420 / 1023),      # Sony: 18% grey = CV 420
    ("slog2", 347.3 / 1023),    # Sony: 18% grey ~ CV 347
    ("vlog", 0.4233),           # Panasonic: 42 IRE
    ("log3g10", 0.3333),        # RED IPP2: 1/3
    ("flog", 0.4598),           # Fujifilm F-Log whitepaper
    ("flog2", 0.3913),          # Fujifilm F-Log2 whitepaper
    ("applelog", 0.4877),       # Apple Log profile whitepaper
])
def test_mid_grey_code_values(log_id, expected):
    got = float(cs.LOG_CURVES[log_id].encode(np.array(0.18)))
    assert abs(got - expected) < 2e-3, (log_id, got)


def test_rec709_oetf_round_trip():
    v = np.linspace(0, 1, 101)
    np.testing.assert_allclose(cs.rec709_oetf(cs.rec709_inverse_oetf(v)), v, atol=1e-9)


def test_gamut_matrix_identity_and_white():
    np.testing.assert_allclose(cs.gamut_matrix("rec709", "rec709"), np.eye(3), atol=1e-9)
    for g in cs.GAMUTS:
        m = cs.gamut_matrix(g, "rec709")
        # Same D65 white: equal-energy RGB stays neutral.
        np.testing.assert_allclose(m @ np.ones(3), np.ones(3), atol=1e-6)


def test_sgamut3cine_to_709_known_matrix():
    m = cs.gamut_matrix("sgamut3cine", "rec709")
    # First row of Sony's published S-Gamut3.Cine -> Rec.709 matrix.
    np.testing.assert_allclose(m[0], [1.6269474, -0.5401385, -0.0868089], atol=2e-3)


def test_oklab_round_trip_and_white():
    rgb = np.random.default_rng(0).random((500, 3))
    np.testing.assert_allclose(cs.oklab_to_linear(cs.linear_to_oklab(rgb)), rgb, atol=1e-6)
    lab = cs.linear_to_oklab(np.ones((1, 3)))
    np.testing.assert_allclose(lab, [[1.0, 0.0, 0.0]], atol=1e-4)


def test_cst_rec709_is_identity():
    v = np.random.default_rng(1).random((100, 3))
    np.testing.assert_allclose(cs.cst_to_rec709(v, "rec709", "rec709"), v, atol=1e-9)
    assert cs.is_identity("rec709", "rec709")


def test_cst_slog3_grey_lands_mid_and_bounded():
    grey = np.full((1, 3), 420 / 1023)
    out = cs.cst_to_rec709(grey, "slog3", "sgamut3cine")
    # 18% scene grey through Rec.709 OETF ~ 0.409
    assert abs(out[0, 0] - 0.409) < 0.03
    assert np.allclose(out[0], out[0, 0], atol=1e-3)  # stays neutral
    ramp = np.linspace(0, 1, 64)[:, None].repeat(3, 1)
    o = cs.cst_to_rec709(ramp, "slog3", "sgamut3cine")
    assert np.all(np.isfinite(o)) and o.min() >= 0 and o.max() <= 1
    assert np.all(np.diff(o[:, 0]) >= -1e-9)  # monotonic


def test_catalog_lists_every_spec_camera():
    ids = {c["id"] for c in cs.catalog()["logs"]}
    for need in ["rec709", "slog3", "slog2", "vlog", "log3g10", "flog", "flog2",
                 "clog2", "clog3", "applelog", "dlogm"]:
        assert need in ids

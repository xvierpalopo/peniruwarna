"""Tahap 3 / Opsi 1: CST accuracy against official specs, filmic highlights, gamut compression, LUT precision.

Reference values: ACES aces-dev v1.3.1 csc CTLs and colour-science 0.4.7 (which cites the vendor papers)."""
import numpy as np
import pytest

from conftest import SLOG_DIR
from peniruwarna_engine import aepreset
from peniruwarna_engine import colorspace as cs
from peniruwarna_engine import lut as lutmod
from peniruwarna_engine import match


# ------------------------------------------------------------------ vendor curves
@pytest.mark.parametrize("log_id,expected", [
    ("clog2", 0.398254693),     # Canon Log 2 v1.2: CV directly (39.2 % IRE)
    ("clog3", 0.343389370),     # Canon Log 3 v1.2 (32.8 % IRE)
    ("arri_logc3", 0.391006832),
    ("arri_logc4", 0.278395837),
    ("bmdfilm_gen5", 0.383561644),
    ("dlog", 0.398764556),      # DJI D-Log white paper
])
def test_mid_grey_exact(log_id, expected):
    assert float(cs.LOG_CURVES[log_id].encode(np.array(0.18))) == pytest.approx(expected, abs=2e-6)


def test_canon_log_not_double_scaled():
    """ACES CLog2/CLog3_CGamut_to_ACES: code value goes straight into the v1.2 formula, x 0.9 reflection."""
    assert float(cs.LOG_CURVES["clog2"].decode(np.array(0.6))) == pytest.approx(1.293975522, rel=1e-6)
    assert float(cs.LOG_CURVES["clog3"].decode(np.array(0.6))) == pytest.approx(1.139523504, rel=1e-6)
    assert float(cs.LOG_CURVES["clog3"].decode(np.array(0.12))) == pytest.approx(-0.002333596, abs=1e-8)


@pytest.mark.parametrize("log_id,xs,ys", [
    ("arri_logc3", [0.001, 0.01, 1, 4, 16], [0.098176655, 0.14648555, 0.570631558, 0.718701631, 0.867335728]),
    ("arri_logc4", [0.001, 0.01, 1, 4, 16], [0.096068436, 0.120829435, 0.427519365, 0.555135049, 0.68422551]),
    ("bmdfilm_gen5", [0.001, 0.01, 1, 4, 16], [0.100749359, 0.16775531, 0.530489625, 0.650641506, 0.771060885]),
])
def test_new_curves_match_reference(log_id, xs, ys):
    np.testing.assert_allclose(cs.LOG_CURVES[log_id].encode(np.array(xs)), ys, atol=2e-8)


@pytest.mark.parametrize("gamut,xy", [
    ("awg3", [(0.684, 0.313), (0.221, 0.848), (0.0861, -0.102)]),
    ("awg4", [(0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)]),
    ("bmdwg_gen5", [(0.7177215, 0.3171181), (0.2280410, 0.8615690), (0.1005841, -0.0820452)]),
])
def test_new_gamut_primaries(gamut, xy):
    np.testing.assert_allclose(cs.GAMUTS[gamut]["xy"], xy, atol=1e-9)


def test_new_profiles_in_catalog_with_default_gamuts():
    logs = {l["id"]: l for l in cs.catalog()["logs"]}
    gamuts = {g["id"] for g in cs.catalog()["gamuts"]}
    for log_id, gamut in [("arri_logc3", "awg3"), ("arri_logc4", "awg4"), ("bmdfilm_gen5", "bmdwg_gen5"),
                          ("dlog", "dgamut"), ("dlogm", "dlogm_native")]:
        assert logs[log_id]["defaultGamut"] == gamut and gamut in gamuts
    assert logs["dlogm"]["approximate"] is True and logs["dlog"]["approximate"] is False


# ------------------------------------------------------------------ D-Log M (measured)
def test_dlogm_uses_measured_curve():
    dec = cs.LOG_CURVES["dlogm"].decode
    assert float(dec(np.array(0.414))) == pytest.approx(0.18, rel=0.02)
    stops = np.log2(dec(np.array([0.2, 0.6, 0.8, 1.0])) / 0.18)
    np.testing.assert_allclose(stops, [-2.07, 1.19, 2.51, 4.08], atol=0.05)


def test_dlogm_round_trip_and_monotone():
    c = cs.LOG_CURVES["dlogm"]
    codes = np.linspace(-0.05, 1.1, 500)
    lin = c.decode(codes)
    assert np.all(np.diff(lin) > 0)
    np.testing.assert_allclose(c.encode(lin), codes, atol=1e-6)


def test_dlogm_native_matrix_keeps_white():
    m = cs.gamut_matrix("dlogm_native", "rec709")
    np.testing.assert_allclose(m[0], [1.29666111, -0.20658848, -0.09007263], atol=1e-6)
    np.testing.assert_allclose(m @ np.ones(3), np.ones(3), atol=1e-6)


# ------------------------------------------------------------------ highlights
def _grey_display(log_id, gamut, stops):
    lin = 0.18 * 2.0 ** np.asarray(stops, float)
    code = cs.LOG_CURVES[log_id].encode(lin)
    return cs.cst_to_rec709(np.stack([code] * 3, -1), log_id, gamut)[..., 1]


def test_slog3_mid_grey_unchanged():
    assert float(_grey_display("slog3", "sgamut3cine", [0.0])[0]) == pytest.approx(0.409, abs=0.005)


def test_slog3_highlights_not_clipped_at_plus3():
    d = _grey_display("slog3", "sgamut3cine", [2, 3, 4, 5, 6])
    assert d[1] < 0.97, "+3 stops must not be white yet"
    assert np.all(np.diff(d) > 0.004), d        # every stop up to +6 still distinct (> 1 code value)
    assert d[-1] < 1.0


def test_bright_saturated_highlight_keeps_hue():
    """Per-channel clipping turns a bright orange lamp yellow; the filmic shoulder keeps its hue."""
    ratio = np.array([1.0, 0.4, 0.1])
    lo = cs.cst_to_rec709(cs.LOG_CURVES["slog3"].encode(0.2 * ratio)[None], "slog3", "rec709")
    hi = cs.cst_to_rec709(cs.LOG_CURVES["slog3"].encode(6.0 * ratio)[None], "slog3", "rec709")
    h_lo, h_hi = (match.hue_deg(cs.display709_to_oklab(v))[0] for v in (lo, hi))
    assert abs(h_hi - h_lo) < 12, (h_lo, h_hi)


def test_wide_gamut_colours_compressed_not_clipped():
    """Saturated S-Gamut3.Cine colours land inside Rec.709 with no channel crushed to 0."""
    rng = np.random.default_rng(3)
    rgb = rng.dirichlet([0.6, 0.6, 0.6], 2000) * 0.5 + 0.02            # strongly saturated camera colours
    out = cs.cst_to_rec709(cs.LOG_CURVES["slog3"].encode(rgb), "slog3", "sgamut3cine")
    lin = cs.rec709_inverse_oetf(out)
    inner = rng.dirichlet([3, 3, 3], 2000) * 0.5 + 0.05                  # in-gamut-ish colours barely move
    assert np.mean(lin.min(axis=-1) <= 1e-6) < 0.02
    m = cs.gamut_matrix("sgamut3cine", "rec709")
    plain = np.clip(cs.rec709_oetf(inner @ m.T), 0, 1)
    got = cs.cst_to_rec709(cs.LOG_CURVES["slog3"].encode(inner), "slog3", "sgamut3cine")
    ok = (inner @ m.T).min(axis=-1) > 0.05
    assert np.abs(got[ok] - plain[ok]).max() < 0.08


# ------------------------------------------------------------------ LUT precision
def test_cst_lut_size_is_65():
    assert match.CST_LUT_SIZE == 65
    assert len(match.bake_cst_lut("slog3", "sgamut3cine")) == 65 ** 3


@pytest.mark.parametrize("log_id", ["slog3", "vlog", "log3g10", "clog2", "applelog", "arri_logc4", "dlogm"])
def test_cst_lut_matches_formula_on_grey(log_id):
    gamut = cs.LOG_CURVES[log_id].default_gamut
    ramp = np.linspace(0, 1, 2049)
    g = np.stack([ramp] * 3, 1)
    err = np.abs(lutmod.apply(match.bake_cst_lut(log_id, gamut), g) - cs.cst_to_rec709(g, log_id, gamut))
    assert err.max() < 0.016, (log_id, err.max())   # v1 33^3 with a hard shoulder: 0.025-0.06


@pytest.mark.skipif(not (SLOG_DIR.exists() and any(SLOG_DIR.glob("*.MP4"))), reason="REAL SLOG footage not present")
def test_cst_lut_matches_formula_on_real_slog3(tmp_out):
    import subprocess
    from peniruwarna_engine import reference as ref
    frame = tmp_out / "slog.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "2", "-i", str(sorted(SLOG_DIR.glob("*.MP4"))[0]),
                    "-frames:v", "1", "-vf", "scale=960:-2", str(frame)], check=True)
    img = ref.load_rgb(str(frame))
    err = np.abs(lutmod.apply(match.bake_cst_lut("slog3", "sgamut3cine"), img)
                 - cs.cst_to_rec709(img, "slog3", "sgamut3cine"))
    assert err.max() < 0.012 and err.mean() < 0.0005, (err.max(), err.mean())   # v1: 0.079 / 0.0009


def test_preset_carries_65_cube_exactly():
    t = np.random.default_rng(5).random((65 ** 3, 3))
    blob = aepreset.build_lut_preset(t, "cst65")
    np.testing.assert_allclose(aepreset.read_clut(blob), t, atol=1.0 / 65535)
    icc = aepreset.extract_icc(blob)
    import struct
    sdat = aepreset._sdat(aepreset.parse(blob))[1]
    assert struct.unpack(">I", sdat[16:20])[0] == len(icc) == struct.unpack(">I", icc[:4])[0]
    # 33^3 presets are unchanged byte-for-byte in layout.
    t33 = np.random.default_rng(6).random((33 ** 3, 3))
    np.testing.assert_allclose(aepreset.read_clut(aepreset.build_lut_preset(t33, "m")), t33, atol=1.0 / 65535)

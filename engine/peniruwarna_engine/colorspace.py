"""Camera log curves, gamut matrices, Rec.709 display encoding and OKLab.

All curves map scene-linear reflectance (0.18 = mid grey) <-> normalized code
value 0..1 (full range as AE sees the decoded footage). Formulas follow vendor
white papers (same constants as colour-science).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class LogCurve:
    id: str
    label: str
    vendor: str
    default_gamut: str
    encode: Callable[[np.ndarray], np.ndarray]
    decode: Callable[[np.ndarray], np.ndarray]
    approximate: bool = False


def _legal(y):  # full -> 10-bit legal code value, normalized
    return (876.0 * y + 64.0) / 1023.0


def _full(y):  # legal -> full
    return (np.asarray(y, dtype=np.float64) * 1023.0 - 64.0) / 876.0


# --- Sony -------------------------------------------------------------------
def slog3_encode(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.01125000,
                    (420.0 + np.log10((np.maximum(x, 0.01125) + 0.01) / 0.19) * 261.5) / 1023.0,
                    (x * (171.2102946929 - 95.0) / 0.01125000 + 95.0) / 1023.0)


def slog3_decode(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y >= 171.2102946929 / 1023.0,
                    10.0 ** ((y * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01,
                    (y * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0))


def _slog1_encode(x):  # S-Log (v1) with 0.9 reflection, legal output
    x = np.asarray(x, dtype=np.float64) / 0.9
    y = np.where(x >= 0, 0.432699 * np.log10(np.maximum(x, 0) + 0.037584) + 0.616596 + 0.03,
                 x * 5.0 + 0.030001222851889303)
    return _legal(y)


def _slog1_decode(y):
    x = _full(y)
    lin = np.where(x >= 0.030001222851889303,
                   10.0 ** ((x - 0.616596 - 0.03) / 0.432699) - 0.037584,
                   (x - 0.030001222851889303) / 5.0)
    return lin * 0.9


def slog2_encode(x):
    return _slog1_encode(np.asarray(x, dtype=np.float64) * 155.0 / 219.0)


def slog2_decode(y):
    return 219.0 * _slog1_decode(y) / 155.0


# --- Panasonic --------------------------------------------------------------
def vlog_encode(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x < 0.01, 5.6 * x + 0.125,
                    0.241514 * np.log10(np.maximum(x, 0.01) + 0.00873) + 0.598206)


def vlog_decode(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y < 0.181, (y - 0.125) / 5.6, 10.0 ** ((y - 0.598206) / 0.241514) - 0.00873)


# --- RED --------------------------------------------------------------------
def log3g10_encode(x):
    x = np.asarray(x, dtype=np.float64) + 0.01
    return np.where(x < 0, x * 15.1927, 0.224282 * np.log10(np.maximum(x, 0) * 155.975327 + 1.0))


def log3g10_decode(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y < 0, y / 15.1927, (10.0 ** (y / 0.224282) - 1.0) / 155.975327) - 0.01


# --- Fujifilm ---------------------------------------------------------------
def _flog_pair(a, b, c, d, e, f, cut1, cut2):
    def enc(x):
        x = np.asarray(x, dtype=np.float64)
        return np.where(x >= cut1, c * np.log10(np.maximum(a * x + b, 1e-10)) + d, e * x + f)

    def dec(y):
        y = np.asarray(y, dtype=np.float64)
        return np.where(y >= cut2, (10.0 ** ((y - d) / c) - b) / a, (y - f) / e)
    return enc, dec


flog_encode, flog_decode = _flog_pair(0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864,
                                      0.00089, 0.100537775223865)
flog2_encode, flog2_decode = _flog_pair(5.555556, 0.064829, 0.245281, 0.384316, 8.799461, 0.092864,
                                        0.000889, 0.100686685370811)


# --- Canon (v1.2: constants already give the normalized code value; 0.9 reflection) --
# ACES aces-dev csc/canon CLog2|CLog3_CGamut_to_ACES.ctl: the code value goes straight into the
# formula (no full<->legal conversion). Tahap 1 applied an extra legal scaling (up to 3 stops off).
def clog2_encode(x):
    x = np.asarray(x, dtype=np.float64) / 0.9
    return np.where(x < 0, -(0.24136077 * np.log10(np.maximum(-x, 0) * 87.09937546 + 1.0)) + 0.092864125,
                    0.24136077 * np.log10(np.maximum(x, 0) * 87.09937546 + 1.0) + 0.092864125)


def clog2_decode(y):
    y = np.asarray(y, dtype=np.float64)
    lin = np.where(y < 0.092864125,
                   -(10.0 ** ((0.092864125 - y) / 0.24136077) - 1.0) / 87.09937546,
                   (10.0 ** ((y - 0.092864125) / 0.24136077) - 1.0) / 87.09937546)
    return lin * 0.9


def clog3_encode(x):
    x = np.asarray(x, dtype=np.float64) / 0.9
    return np.where(x < -0.014, -0.36726845 * np.log10(np.maximum(-x, 0) * 14.98325 + 1.0) + 0.12783901,
                    np.where(x <= 0.014, 1.9754798 * x + 0.12512219,
                             0.36726845 * np.log10(np.maximum(x, 0) * 14.98325 + 1.0) + 0.12240537))


def clog3_decode(y):
    y = np.asarray(y, dtype=np.float64)
    lin = np.where(y < 0.097465473, -(10.0 ** ((0.12783901 - y) / 0.36726845) - 1.0) / 14.98325,
                   np.where(y <= 0.15277891, (y - 0.12512219) / 1.9754798,
                            (10.0 ** ((y - 0.12240537) / 0.36726845) - 1.0) / 14.98325))
    return lin * 0.9


# --- ARRI -------------------------------------------------------------------
# LogC3 EI 800 (ACES csc/arri LogC_EI800_AWG_to_ACES.ctl, "ALEXA LogC Curve - Usage in VFX").
_LC3 = dict(cut=0.010591, a=5.555556, b=0.052272, c=0.247190, d=0.385537, e=5.367655, f=0.092809)


def logc3_encode(x):
    x = np.asarray(x, dtype=np.float64)
    k = _LC3
    return np.where(x > k["cut"], k["c"] * np.log10(np.maximum(k["a"] * x + k["b"], 1e-10)) + k["d"],
                    k["e"] * x + k["f"])


def logc3_decode(y):
    y = np.asarray(y, dtype=np.float64)
    k = _LC3
    return np.where(y > k["e"] * k["cut"] + k["f"], (10.0 ** ((y - k["d"]) / k["c"]) - k["b"]) / k["a"],
                    (y - k["f"]) / k["e"])


# LogC4 (ARRI LogC4 Logarithmic Color Space Specification).
_LC4_A = (2.0 ** 18 - 16) / 117.45
_LC4_B = (1023.0 - 95.0) / 1023.0
_LC4_C = 95.0 / 1023.0
_LC4_S = (7 * np.log(2) * 2.0 ** (7 - 14 * _LC4_C / _LC4_B)) / (_LC4_A * _LC4_B)
_LC4_T = (2.0 ** (14 * (-_LC4_C / _LC4_B) + 6) - 64) / _LC4_A


def logc4_encode(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= _LC4_T, (np.log2(np.maximum(_LC4_A * x + 64, 1e-10)) - 6) / 14 * _LC4_B + _LC4_C,
                    (x - _LC4_T) / _LC4_S)


def logc4_decode(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y >= 0, (2.0 ** (14 * (y - _LC4_C) / _LC4_B + 6) - 64) / _LC4_A, y * _LC4_S + _LC4_T)


# --- Blackmagic Film Generation 5 (ACES csc/blackmagic_design) ---------------
_BM5 = dict(A=0.08692876065491224, B=0.005494072432257808, C=0.5300133392291939, D=8.283605932402494,
            E=0.09246575342465753, cut=0.005)


def bmd5_encode(x):
    x = np.asarray(x, dtype=np.float64)
    k = _BM5
    return np.where(x < k["cut"], k["D"] * x + k["E"], k["A"] * np.log(np.maximum(x + k["B"], 1e-10)) + k["C"])


def bmd5_decode(y):
    y = np.asarray(y, dtype=np.float64)
    k = _BM5
    return np.where(y < k["D"] * k["cut"] + k["E"], (y - k["E"]) / k["D"], np.exp((y - k["C"]) / k["A"]) - k["B"])


# --- Apple ------------------------------------------------------------------
_AL = dict(R0=-0.05641088, Rt=0.01, c=47.28711236, beta=0.00964052, gamma=0.08550479, delta=0.69336945)


def applelog_encode(x):
    x = np.asarray(x, dtype=np.float64)
    k = _AL
    return np.where(x >= k["Rt"], k["gamma"] * np.log2(np.maximum(x, k["Rt"]) + k["beta"]) + k["delta"],
                    np.where(x >= k["R0"], k["c"] * (x - k["R0"]) ** 2, 0.0))


def applelog_decode(y):
    y = np.asarray(y, dtype=np.float64)
    k = _AL
    pt = k["c"] * (k["Rt"] - k["R0"]) ** 2
    return np.where(y >= pt, 2.0 ** ((y - k["delta"]) / k["gamma"]) - k["beta"],
                    np.where(y >= 0, np.sqrt(np.maximum(y, 0) / k["c"]) + k["R0"], k["R0"]))


# --- DJI --------------------------------------------------------------------
# D-Log: DJI "White Paper on D-Log and D-Gamut of DJI Cinema Color System" (2017).
def dlog_encode(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0078, 6.025 * x + 0.0929,
                    np.log10(np.maximum(x * 0.9892 + 0.0108, 1e-10)) * 0.256663 + 0.584555)


def dlog_decode(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= 0.14, (y - 0.0929) / 6.025, (10.0 ** (3.89616 * y - 2.27752) - 0.0108) / 0.9892)


# D-Log M: DJI publishes no formula. Chart-measured curve (Osmo Action 6, MIT, data/), 18 % grey at
# code 0.414, linear toe below 0 and log extension above 1 exactly like the source DCTL.
def _load_dlogm():
    path = os.path.join(os.path.dirname(__file__), "data", "dlogm_osmo_action6.txt")
    with open(path, encoding="ascii") as f:
        vals = [float(line) for line in f if line.strip() and not line.startswith("#")]
    return np.array(vals)


_DLM = _load_dlogm()
_DLM_CODES = np.linspace(0.0, 1.0, len(_DLM))
_DLM_TOP, _DLM_TOE = 8.88492387, 0.11155641


def dlogm_decode(y):
    y = np.asarray(y, dtype=np.float64)
    mid = np.interp(np.clip(y, 0, 1), _DLM_CODES, _DLM)
    return np.where(y <= 0, y * _DLM_TOE, np.where(y >= 1, _DLM[-1] * 2.0 ** ((y - 1) * _DLM_TOP), mid))


def dlogm_encode(x):
    x = np.asarray(x, dtype=np.float64)
    mid = np.interp(np.clip(x, 0, _DLM[-1]), _DLM, _DLM_CODES)
    top = 1 + np.log2(np.maximum(x, 1e-10) / _DLM[-1]) / _DLM_TOP
    return np.where(x <= 0, x / _DLM_TOE, np.where(x >= _DLM[-1], top, mid))


# --- Rec.709 ----------------------------------------------------------------
def rec709_oetf(lin):
    lin = np.clip(np.asarray(lin, dtype=np.float64), 0.0, None)
    return np.where(lin < 0.018, 4.5 * lin, 1.099 * np.power(lin, 0.45) - 0.099)


def rec709_inverse_oetf(v):
    v = np.clip(np.asarray(v, dtype=np.float64), 0.0, None)
    return np.where(v < 0.081, v / 4.5, np.power((v + 0.099) / 1.099, 1.0 / 0.45))


LOG_CURVES: dict[str, LogCurve] = {c.id: c for c in [
    LogCurve("rec709", "Rec.709 / sRGB (no log)", "Generic", "rec709", rec709_oetf, rec709_inverse_oetf),
    LogCurve("slog3", "S-Log3", "Sony", "sgamut3cine", slog3_encode, slog3_decode),
    LogCurve("slog2", "S-Log2", "Sony", "sgamut", slog2_encode, slog2_decode),
    LogCurve("vlog", "V-Log", "Panasonic", "vgamut", vlog_encode, vlog_decode),
    LogCurve("log3g10", "Log3G10", "RED", "redwidegamut", log3g10_encode, log3g10_decode),
    LogCurve("flog", "F-Log", "Fujifilm", "fgamut", flog_encode, flog_decode),
    LogCurve("flog2", "F-Log2", "Fujifilm", "fgamut", flog2_encode, flog2_decode),
    LogCurve("clog2", "Canon Log 2", "Canon", "cinemagamut", clog2_encode, clog2_decode),
    LogCurve("clog3", "Canon Log 3", "Canon", "cinemagamut", clog3_encode, clog3_decode),
    LogCurve("applelog", "Apple Log", "Apple", "rec2020", applelog_encode, applelog_decode),
    LogCurve("dlogm", "D-Log M", "DJI", "dlogm_native", dlogm_encode, dlogm_decode, approximate=True),
    LogCurve("dlog", "D-Log", "DJI", "dgamut", dlog_encode, dlog_decode),
    LogCurve("arri_logc3", "LogC3 (EI 800)", "ARRI", "awg3", logc3_encode, logc3_decode),
    LogCurve("arri_logc4", "LogC4", "ARRI", "awg4", logc4_encode, logc4_decode),
    LogCurve("bmdfilm_gen5", "Blackmagic Film Gen 5", "Blackmagic", "bmdwg_gen5", bmd5_encode, bmd5_decode),
]}

# Primaries (xy) - all D65 white.
_D65 = (0.3127, 0.3290)
GAMUTS: dict[str, dict] = {
    "rec709": {"label": "Rec.709 / sRGB", "xy": [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]},
    "rec2020": {"label": "Rec.2020", "xy": [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]},
    "sgamut3cine": {"label": "S-Gamut3.Cine", "xy": [(0.766, 0.275), (0.225, 0.800), (0.089, -0.087)]},
    "sgamut": {"label": "S-Gamut / S-Gamut3", "xy": [(0.730, 0.280), (0.140, 0.855), (0.100, -0.050)]},
    "vgamut": {"label": "V-Gamut", "xy": [(0.730, 0.280), (0.165, 0.840), (0.100, -0.030)]},
    "redwidegamut": {"label": "REDWideGamutRGB",
                     "xy": [(0.780308, 0.304253), (0.121595, 1.493994), (0.095612, -0.084589)]},
    "fgamut": {"label": "F-Gamut", "xy": [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]},
    "cinemagamut": {"label": "Cinema Gamut", "xy": [(0.740, 0.270), (0.170, 1.140), (0.080, -0.100)]},
    "dgamut": {"label": "D-Gamut", "xy": [(0.71, 0.31), (0.21, 0.88), (0.09, -0.08)]},
    # Measured camera-native -> linear Rec.709 (D-Log M has no published gamut), see data/.
    "dlogm_native": {"label": "D-Log M native (ukur)",
                     "to709": [[1.29666111, -0.20658848, -0.09007263],
                               [-0.09630218, 1.14054073, -0.04423855],
                               [-0.07450450, -0.15300436, 1.22750886]]},
    "awg3": {"label": "ARRI Wide Gamut 3", "xy": [(0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020)]},
    "awg4": {"label": "ARRI Wide Gamut 4", "xy": [(0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)]},
    # Blackmagic white is (0.312717, 0.3290312): < 3e-5 from D65, treated as D65 (no CAT needed).
    "bmdwg_gen5": {"label": "Blackmagic Wide Gamut Gen 5",
                   "xy": [(0.7177215, 0.3171181), (0.2280410, 0.8615690), (0.1005841, -0.0820452)]},
}


def _xy_to_xyz(xy):
    def col(x, y):
        return np.array([x / y, 1.0, (1 - x - y) / y])
    p = np.stack([col(*c) for c in xy], axis=1)
    s = np.linalg.solve(p, col(*_D65))
    return p * s


def _rgb_to_xyz(gamut_id):
    g = GAMUTS[gamut_id]
    if "to709" in g:
        return _xy_to_xyz(GAMUTS["rec709"]["xy"]) @ np.array(g["to709"])
    return _xy_to_xyz(g["xy"])


def gamut_matrix(src: str, dst: str) -> np.ndarray:
    return np.linalg.solve(_rgb_to_xyz(dst), _rgb_to_xyz(src))


def is_identity(log_id: str, gamut_id: str) -> bool:
    return log_id == "rec709" and gamut_id == "rec709"


def _validate(log_id, gamut_id):
    if log_id not in LOG_CURVES:
        raise KeyError("log:" + log_id)
    if gamut_id not in GAMUTS:
        raise KeyError("gamut:" + gamut_id)


# --- Display rendering for log footage ---------------------------------------
KNEE = 0.6            # linear Rec.709 where the shoulder starts (display ~0.80); mid grey untouched
SHOULDER = 0.4        # asymptote = KNEE + SHOULDER = 1.0; +6 stops over grey still below 0.995
PATH_TO_WHITE = 0.6   # how far very bright saturated colours desaturate toward white (film-like)
NORM_POWER = 4        # smooth p-norm instead of max(RGB): no crease on the grey axis -> LUT-friendly
SOFT_CLIP = 0.97      # per-channel C1 soft clip toward 1.0 (no hard kink for the 3D LUT)
GC_THRESHOLD = 0.8    # ACES RGC: colours less saturated than this are not touched
GC_POWER = 1.2


def highlight_rolloff(lin, knee=KNEE, span=SHOULDER):
    """C1-smooth rational shoulder above `knee`, asymptotic to knee + span (scalar/array)."""
    lin = np.asarray(lin, dtype=np.float64)
    u = np.maximum(lin - knee, 0.0)
    return np.where(lin > knee, knee + span * u / (u + span), lin)


def _gamut_limits(gamut_id):
    """Per-channel RGC limit = largest distance any colour of the camera gamut reaches in Rec.709."""
    if gamut_id in _GC_CACHE:
        return _GC_CACHE[gamut_id]
    v = np.linspace(0, 1, 33)
    a, b = [x.ravel() for x in np.meshgrid(v, v)]
    faces = []
    for ch in range(3):            # surface of the camera RGB cube (one channel at 0 or 1)
        for val in (0.0, 1.0):
            f = np.zeros((len(a), 3))
            others = [c for c in range(3) if c != ch]
            f[:, ch], f[:, others[0]], f[:, others[1]] = val, a, b
            faces.append(f)
    rgb = np.concatenate(faces) @ gamut_matrix(gamut_id, "rec709").T
    ach = rgb.max(axis=1, keepdims=True)
    ok = ach[:, 0] > 1e-6
    d = (ach[ok] - rgb[ok]) / ach[ok]
    lim = d.max(axis=0)
    _GC_CACHE[gamut_id] = lim
    return lim


_GC_CACHE: dict = {}


def _rgc_curve(d, thr, lim, pwr=GC_POWER):
    s = (lim - thr) / (((1.0 - thr) / (lim - thr)) ** (-pwr) - 1.0) ** (1.0 / pwr)
    nd = np.maximum(d - thr, 0.0) / s
    return np.where(d < thr, d, thr + s * nd / (1.0 + nd ** pwr) ** (1.0 / pwr))


def gamut_compress(lin, gamut_id):
    """ACES Reference Gamut Compression toward the Rec.709 boundary: hue-stable, smooth, no clipping
    for colours inside the camera gamut (its most saturated colours land exactly on the boundary)."""
    lim = _gamut_limits(gamut_id)
    lin = np.asarray(lin, dtype=np.float64)
    ach = lin.max(axis=-1, keepdims=True)
    safe = np.where(ach > 1e-10, ach, 1.0)
    d = np.where(ach > 1e-10, (ach - lin) / safe, 0.0)
    out_d = d.copy()
    for c in range(3):
        if lim[c] > 1.0 + 1e-6:
            out_d[..., c] = _rgc_curve(d[..., c], GC_THRESHOLD, lim[c])
    return np.where(ach > 1e-10, ach - out_d * safe, lin)


def filmic_shoulder(lin):
    """Hue-preserving highlight roll-off + gentle path to white for bright colours.

    The roll-off is driven by a smooth p-norm of RGB (grey -> itself), so the curve has no crease on
    the neutral axis and a 3D LUT reproduces it closely; a narrow C1 soft clip keeps every channel <= 1."""
    lin = np.maximum(np.asarray(lin, dtype=np.float64), 0.0)
    n = np.mean(lin ** NORM_POWER, axis=-1, keepdims=True) ** (1.0 / NORM_POWER)
    n2 = highlight_rolloff(n)
    scale = np.where(n > 1e-10, n2 / np.where(n > 1e-10, n, 1.0), 1.0)
    out = lin * scale
    out = out + (n2 - out) * (PATH_TO_WHITE * (1.0 - scale))
    return highlight_rolloff(out, knee=SOFT_CLIP, span=1.0 - SOFT_CLIP)


def cst_to_rec709(rgb: np.ndarray, log_id: str, gamut_id: str) -> np.ndarray:
    """Camera code values -> Rec.709 display-encoded (0..1). Identity for rec709/rec709."""
    _validate(log_id, gamut_id)
    rgb = np.asarray(rgb, dtype=np.float64)
    if is_identity(log_id, gamut_id):
        return rgb.copy()
    lin = LOG_CURVES[log_id].decode(rgb)
    lin_709 = (lin.reshape(-1, 3) @ gamut_matrix(gamut_id, "rec709").T).reshape(lin.shape)
    lin = gamut_compress(lin_709, gamut_id)
    return np.clip(rec709_oetf(filmic_shoulder(lin)), 0.0, 1.0)


# --- OKLab (input: linear Rec.709/sRGB primaries) ---------------------------
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def linear_to_oklab(rgb):
    a = np.asarray(rgb, dtype=np.float64)
    sh = a.shape
    lms = a.reshape(-1, 3) @ _M1.T
    return (np.cbrt(lms) @ _M2.T).reshape(sh)


def oklab_to_linear(lab):
    a = np.asarray(lab, dtype=np.float64)
    sh = a.shape
    lms = a.reshape(-1, 3) @ _M2_INV.T
    return ((lms ** 3) @ _M1_INV.T).reshape(sh)


def display709_to_oklab(v):
    return linear_to_oklab(rec709_inverse_oetf(v))


def oklab_to_display709(lab):
    return rec709_oetf(oklab_to_linear(lab))


def catalog() -> dict:
    return {
        "logs": [{"id": c.id, "label": c.label, "vendor": c.vendor, "defaultGamut": c.default_gamut,
                  "approximate": c.approximate} for c in LOG_CURVES.values()],
        "gamuts": [{"id": k, "label": v["label"]} for k, v in GAMUTS.items()],
    }

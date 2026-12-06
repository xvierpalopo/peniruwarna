"""Camera log curves, gamut matrices, Rec.709 display encoding and OKLab.

All curves map scene-linear reflectance (0.18 = mid grey) <-> normalized code
value 0..1 (full range as AE sees the decoded footage). Formulas follow vendor
white papers (same constants as colour-science).
"""
from __future__ import annotations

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


# --- Canon (v1.2 with 0.9 reflection, legal range) --------------------------
def clog2_encode(x):
    x = np.asarray(x, dtype=np.float64) / 0.9
    y = np.where(x < 0, -(0.24136077 * np.log10(np.maximum(-x, 0) * 87.09937546 + 1.0)) + 0.092864125,
                 0.24136077 * np.log10(np.maximum(x, 0) * 87.09937546 + 1.0) + 0.092864125)
    return _legal(y)


def clog2_decode(y):
    x = _full(y)
    lin = np.where(x < 0.092864125,
                   -(10.0 ** ((0.092864125 - x) / 0.24136077) - 1.0) / 87.09937546,
                   (10.0 ** ((x - 0.092864125) / 0.24136077) - 1.0) / 87.09937546)
    return lin * 0.9


def clog3_encode(x):
    x = np.asarray(x, dtype=np.float64) / 0.9
    y = np.where(x < -0.014, -0.36726845 * np.log10(np.maximum(-x, 0) * 14.98325 + 1.0) + 0.12783901,
                 np.where(x <= 0.014, 1.9754798 * x + 0.12512219,
                          0.36726845 * np.log10(np.maximum(x, 0) * 14.98325 + 1.0) + 0.12240537))
    return _legal(y)


def clog3_decode(y):
    x = _full(y)
    lin = np.where(x < 0.097465473, -(10.0 ** ((0.12783901 - x) / 0.36726845) - 1.0) / 14.98325,
                   np.where(x <= 0.15277891, (x - 0.12512219) / 1.9754798,
                            (10.0 ** ((x - 0.12240537) / 0.36726845) - 1.0) / 14.98325))
    return lin * 0.9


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


# --- DJI (D-Log white paper; D-Log M has no published formula) --------------
def dlog_encode(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0078, 6.025 * x + 0.0929,
                    np.log10(np.maximum(x * 0.9892 + 0.0108, 1e-10)) * 0.256663 + 0.584555)


def dlog_decode(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= 0.14, (y - 0.0929) / 6.025, (10.0 ** (3.89616 * y - 2.27752) - 0.0108) / 0.9892)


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
    LogCurve("dlogm", "D-Log M", "DJI", "dgamut", dlog_encode, dlog_decode, approximate=True),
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
}


def _rgb_to_xyz(xy):
    def col(x, y):
        return np.array([x / y, 1.0, (1 - x - y) / y])
    p = np.stack([col(*c) for c in xy], axis=1)
    s = np.linalg.solve(p, col(*_D65))
    return p * s


def gamut_matrix(src: str, dst: str) -> np.ndarray:
    return np.linalg.solve(_rgb_to_xyz(GAMUTS[dst]["xy"]), _rgb_to_xyz(GAMUTS[src]["xy"]))


def is_identity(log_id: str, gamut_id: str) -> bool:
    return log_id == "rec709" and gamut_id == "rec709"


def _validate(log_id, gamut_id):
    if log_id not in LOG_CURVES:
        raise KeyError("log:" + log_id)
    if gamut_id not in GAMUTS:
        raise KeyError("gamut:" + gamut_id)


def highlight_rolloff(lin, knee=0.8, ceiling=1.0):
    """Soft shoulder above `knee`, asymptotic to `ceiling` (keeps log highlights from hard-clipping)."""
    lin = np.asarray(lin, dtype=np.float64)
    span = ceiling - knee
    over = np.maximum(lin - knee, 0.0)
    return np.where(lin > knee, knee + span * np.tanh(over / span), lin)


def cst_to_rec709(rgb: np.ndarray, log_id: str, gamut_id: str) -> np.ndarray:
    """Camera code values -> Rec.709 display-encoded (0..1). Identity for rec709/rec709."""
    _validate(log_id, gamut_id)
    rgb = np.asarray(rgb, dtype=np.float64)
    if is_identity(log_id, gamut_id):
        return rgb.copy()
    lin = LOG_CURVES[log_id].decode(rgb)
    lin = lin @ gamut_matrix(gamut_id, "rec709").T
    lin = highlight_rolloff(np.maximum(lin, 0.0))
    return np.clip(rec709_oetf(lin), 0.0, 1.0)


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
    lms = np.asarray(rgb, dtype=np.float64) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_linear(lab):
    lms = np.asarray(lab, dtype=np.float64) @ _M2_INV.T
    return (lms ** 3) @ _M1_INV.T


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

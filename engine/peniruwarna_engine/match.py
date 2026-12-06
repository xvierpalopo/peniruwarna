"""Colour matching: source frame + reference -> Pre-Balance values + Film Match LUT.

Working domain for the LUT = Rec.709 display-encoded values AFTER `[PW] 01 CST In`
and `[PW] 02 Pre-Balance` (exactly what layer 03 receives in After Effects).
Matching happens in OKLab:
  * L     : quantile (CDF) mapping, monotone + slope-limited, blended 85 %.
  * a, b  : per-tone-band mean shift + global 2x2 Monge-Kantorovich covariance map.
  * skin  : optional separate transfer for skin vs surroundings, and/or hue lock.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import colorspace as cs
from . import lut as lutmod
from . import skin as skinmod

TONE_WEIGHT = 0.85
BAND_CENTERS = np.array([0.2, 0.5, 0.8])
BAND_WIDTH = 0.2
MIN_SAMPLES = 200
PROTECT_AMOUNT = 0.95
HIGHLIGHT_NEUTRAL = 0.9       # share of the a/b shift removed from bright, near-neutral colours
WB_MAX_GAIN, WB_MIN_GAIN = 1.33, 0.75
HEADROOM = 0.98               # Pre-Balance may not push the 99.5th percentile above this
MAX_SAMPLES = 80000


# ------------------------------------------------------------------ transfer
def _band_weights(L):
    w = np.exp(-0.5 * ((L[:, None] - BAND_CENTERS[None]) / BAND_WIDTH) ** 2)
    return w / w.sum(axis=1, keepdims=True)


def _sqrtm_psd(m):
    vals, vecs = np.linalg.eigh((m + m.T) / 2)
    return (vecs * np.sqrt(np.maximum(vals, 1e-12))) @ vecs.T


@dataclass
class Transfer:
    lx: np.ndarray
    ly: np.ndarray
    src_means: np.ndarray   # 3 bands x 2
    tgt_means: np.ndarray
    ab_matrix: np.ndarray   # 2x2

    def apply(self, lab):
        lab = np.asarray(lab, dtype=np.float64)
        out = np.empty_like(lab)
        L = np.interp(lab[:, 0], self.lx, self.ly)
        out[:, 0] = L
        w_src = _band_weights(lab[:, 0])
        w_tgt = _band_weights(L)
        ms = w_src @ self.src_means
        mt = w_tgt @ self.tgt_means
        out[:, 1:] = (lab[:, 1:] - ms) @ self.ab_matrix.T + mt
        return out

    @staticmethod
    def identity():
        return Transfer(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.zeros((3, 2)), np.zeros((3, 2)), np.eye(2))


def _tone_curve(src_L, tgt_L):
    q = np.linspace(0.01, 0.99, 33)
    xs, ys = np.quantile(src_L, q), np.quantile(tgt_L, q)
    xs, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    x = np.concatenate([[0.0], xs, [1.0]])
    y = np.concatenate([[max(0.0, ys[0] - xs[0])], ys, [min(1.0, ys[-1] + (1.0 - xs[-1]))]])
    # Monotone + slope limits (0.3 .. 3) keep the curve free of crush/banding.
    for _ in range(4):
        dy = np.clip(np.diff(y), 0.3 * np.diff(x), 3.0 * np.diff(x))
        y = np.concatenate([[y[0]], y[0] + np.cumsum(dy)])
    y = np.clip(y, 0, 1)
    y = x + TONE_WEIGHT * (y - x)
    return x, np.maximum.accumulate(y)


def fit_transfer(src_lab, tgt_lab) -> Transfer:
    if len(src_lab) < MIN_SAMPLES or len(tgt_lab) < MIN_SAMPLES:
        return Transfer.identity()
    lx, ly = _tone_curve(src_lab[:, 0], tgt_lab[:, 0])
    ws = _band_weights(np.interp(src_lab[:, 0], lx, ly))
    wt = _band_weights(tgt_lab[:, 0])
    src_means = (ws.T @ src_lab[:, 1:]) / (ws.sum(axis=0)[:, None] + 1e-9)
    tgt_means = (wt.T @ tgt_lab[:, 1:]) / (wt.sum(axis=0)[:, None] + 1e-9)
    cs_ = np.cov((src_lab[:, 1:] - _band_weights(src_lab[:, 0]) @ src_means).T) + np.eye(2) * 1e-5
    ct = np.cov((tgt_lab[:, 1:] - wt @ tgt_means).T) + np.eye(2) * 1e-5
    s_half = _sqrtm_psd(cs_)
    s_inv = np.linalg.inv(s_half)
    T = s_inv @ _sqrtm_psd(s_half @ ct @ s_half) @ s_inv
    vals, vecs = np.linalg.eigh((T + T.T) / 2)
    T = (vecs * np.clip(vals, 0.5, 1.8)) @ vecs.T
    return Transfer(lx, ly, src_means, tgt_means, T)


# ------------------------------------------------------------------ skin ops
def _protect(lab_in, lab_out):
    """Keep the input hue, limit chroma change, keep matched lightness."""
    out = lab_out.copy()
    c_in = np.hypot(lab_in[:, 1], lab_in[:, 2])
    c_out = np.hypot(lab_out[:, 1], lab_out[:, 2])
    c = np.clip(c_out, 0.85 * c_in, 1.15 * c_in)
    h = np.arctan2(lab_in[:, 2], lab_in[:, 1])
    out[:, 1], out[:, 2] = c * np.cos(h), c * np.sin(h)
    return out


def _hue_keep_transfer(env: Transfer) -> Transfer:
    """Tone from the environment match, colour untouched (skin target missing)."""
    return Transfer(env.lx, env.ly, np.zeros((3, 2)), np.zeros((3, 2)), np.eye(2))


# ------------------------------------------------------------------ model
@dataclass
class GradeModel:
    """Everything needed to evaluate the Film Match on any OKLab colour."""
    t_all: Transfer
    t_env: Transfer | None
    t_skin: Transfer | None
    skin_model: skinmod.SkinModel | None
    separate: bool
    protect: bool

    def apply(self, lab):
        if self.separate and self.skin_model is not None:
            w = self.skin_model.membership(lab)[:, None]
            out = (1 - w) * self.t_env.apply(lab) + w * self.t_skin.apply(lab)
        else:
            out = self.t_all.apply(lab)
        if self.protect and self.skin_model is not None:
            # Firm inside the skin core, soft at the edge of the skin cluster.
            w = PROTECT_AMOUNT * skinmod.smoothstep(0.05, 0.6, self.skin_model.membership(lab))[:, None]
            out = (1 - w) * out + w * _protect(lab, out)
        # Highlight neutrality: near-white input (sky, practicals) keeps its own colour, so a
        # very warm reference cannot tint clipped/bright highlights pink. Tone still follows.
        w = HIGHLIGHT_NEUTRAL * highlight_weight(lab)[:, None]
        out[:, 1:] = (1 - w) * out[:, 1:] + w * lab[:, 1:]
        return out


def highlight_weight(lab):
    """1 for bright (L > 0.90), near-neutral (chroma < 0.03) colours, fading out by L 0.72 / chroma 0.08."""
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    return skinmod.smoothstep(0.72, 0.90, lab[:, 0]) * (1 - skinmod.smoothstep(0.03, 0.08, chroma))


def _subsample(x, n=MAX_SAMPLES, seed=0):
    if len(x) <= n:
        return x
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


def build_model(src_rgb, src_skin_mask, src_skin_model, tgt_rgb, tgt_skin_mask, separate, protect):
    """src_rgb: HxWx3 display (pre-balanced). tgt_rgb: Nx3 or HxWx3 display. masks: same leading shape."""
    s = cs.display709_to_oklab(src_rgb.reshape(-1, 3))
    t = cs.display709_to_oklab(tgt_rgb.reshape(-1, 3))
    sm = src_skin_mask.reshape(-1)
    tm = tgt_skin_mask.reshape(-1) if tgt_skin_mask is not None else np.zeros(len(t), bool)
    t_all = fit_transfer(_subsample(s), _subsample(t))
    t_env = t_skin = None
    if separate and src_skin_model is not None:
        enough_env = (~sm).sum() >= MIN_SAMPLES and (~tm).sum() >= MIN_SAMPLES
        t_env = fit_transfer(_subsample(s[~sm]), _subsample(t[~tm])) if enough_env else t_all
        if tm.sum() >= MIN_SAMPLES and sm.sum() >= MIN_SAMPLES:
            t_skin = fit_transfer(_subsample(s[sm]), _subsample(t[tm]))
        else:
            t_skin = _hue_keep_transfer(t_env)
    return GradeModel(t_all, t_env, t_skin, src_skin_model, separate, protect)


# ------------------------------------------------------------------ LUT bake
def _to_display_in_gamut(lab):
    """OKLab -> Rec.709 display, compressing chroma (not clipping) when out of gamut."""
    lab = lab.copy()
    lab[:, 0] = np.clip(lab[:, 0], 0.0, 1.0)
    lo, hi = np.zeros(len(lab)), np.ones(len(lab))
    lin = cs.oklab_to_linear(lab)
    bad = np.any((lin < -1e-6) | (lin > 1 + 1e-6), axis=1)
    if bad.any():
        sub = lab[bad]
        lo_b, hi_b = lo[bad], hi[bad]
        for _ in range(14):
            mid = (lo_b + hi_b) / 2
            trial = np.column_stack([sub[:, 0], sub[:, 1] * mid, sub[:, 2] * mid])
            ok = np.all((cs.oklab_to_linear(trial) >= -1e-6) & (cs.oklab_to_linear(trial) <= 1 + 1e-6), axis=1)
            lo_b = np.where(ok, mid, lo_b)
            hi_b = np.where(ok, hi_b, mid)
        sub[:, 1:] *= lo_b[:, None]
        lab[bad] = sub
        lin = cs.oklab_to_linear(lab)
    return cs.rec709_oetf(np.clip(lin, 0, 1))


def bake_lut(model: GradeModel, size: int = lutmod.DEFAULT_SIZE) -> np.ndarray:
    g = lutmod.grid(size)
    lab = cs.display709_to_oklab(g)
    return lutmod.sanitize(_to_display_in_gamut(model.apply(lab)))


def bake_cst_lut(log_id: str, gamut_id: str, size: int = lutmod.DEFAULT_SIZE) -> np.ndarray:
    return lutmod.sanitize(cs.cst_to_rec709(lutmod.grid(size), log_id, gamut_id))


# ------------------------------------------------------------------ pre-balance
ENCODED_GAMMA = 2.2  # AE Exposure with "Bypass Linear Light Conversion" = gain on encoded values


@dataclass
class PreBalance:
    exposure_stops: float      # linear-light stops (human readable)
    wb_gains: tuple            # linear-light RGB gains, G = 1
    channel_stops: tuple       # what AE's Exposure effect gets (encoded domain, bypass linear)

    def apply(self, rgb):
        gains = 2.0 ** np.array(self.channel_stops)
        return np.clip(rgb * gains, 0, 1)

    def to_dict(self):
        return {"exposureStops": round(self.exposure_stops, 4),
                "wbGains": [round(g, 4) for g in self.wb_gains],
                "channelStops": [round(s, 4) for s in self.channel_stops],
                "bypassLinear": True}


def _luma(lin):
    return lin @ np.array([0.2126, 0.7152, 0.0722])


def compute_prebalance(src_rgb, src_skin_mask, tgt_rgb) -> PreBalance:
    s = src_rgb.reshape(-1, 3)
    lin_s = cs.rec709_inverse_oetf(s)
    lin_t = cs.rec709_inverse_oetf(tgt_rgb.reshape(-1, 3))
    med_s = max(float(np.median(_luma(lin_s))), 1e-4)
    med_t = max(float(np.median(_luma(lin_t))), 1e-4)
    exposure = float(np.clip(0.5 * np.log2(med_t / med_s), -1.5, 1.5))
    # White balance from near-neutral, non-skin, mid-tone pixels.
    lab = cs.linear_to_oklab(lin_s)
    neutral = (np.hypot(lab[:, 1], lab[:, 2]) < 0.04) & (lab[:, 0] > 0.25) & (lab[:, 0] < 0.92)
    neutral &= ~src_skin_mask.reshape(-1)
    if neutral.mean() >= 0.02:
        mean, amount = lin_s[neutral].mean(axis=0), 0.7
    else:
        mean, amount = lin_s.mean(axis=0), 0.3
    dev = amount * (mean[1] / np.maximum(mean, 1e-4) - 1.0)
    # Out-of-range estimate: shrink the whole correction (keeps its direction) instead of
    # clipping one channel, which would twist the cast into a new hue.
    over = max(dev.max() / (WB_MAX_GAIN - 1.0), dev.min() / (WB_MIN_GAIN - 1.0), 1.0)
    dev = dev / over
    gains = 1.0 + dev * _highlight_veto(lin_s, lab, dev)
    # Headroom: never clip more of the picture than the source already does.
    enc_gain = 2.0 ** ((exposure + np.log2(gains)) / ENCODED_GAMMA)
    p_src = float(np.percentile(s.max(axis=1), 99.5))
    p_out = float(np.percentile((s * enc_gain).max(axis=1), 99.5))
    limit = max(HEADROOM, p_src)
    if p_out > limit:
        exposure += ENCODED_GAMMA * np.log2(limit / p_out)
    lin_stops = exposure + np.log2(gains)
    return PreBalance(float(exposure), tuple(float(g) for g in gains),
                      tuple(float(v) for v in lin_stops / ENCODED_GAMMA))


def _highlight_veto(lin, lab, dev, max_chroma=0.012):
    """Share (0..1) of the WB correction allowed by the scene's bright neutrals (sky, white walls).

    If unclipped near-white pixels exist and the full correction would push them off neutral,
    the estimate is wrong for this scene (e.g. foliage), so the correction is scaled back."""
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    bright = (lab[:, 0] > 0.85) & (chroma < 0.04) & (lin.max(axis=1) < 0.99)
    if bright.mean() < 0.002:
        return 1.0
    ref = lin[bright].mean(axis=0)
    limit = max(max_chroma, float(np.hypot(*cs.linear_to_oklab(ref[None])[0, 1:])))
    for t in (1.0, 0.8, 0.6, 0.4, 0.2, 0.1):
        moved = cs.linear_to_oklab((ref * (1.0 + t * dev))[None])[0]
        if np.hypot(moved[1], moved[2]) <= limit:
            return t
    return 0.0


def hue_deg(lab):
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))

"""Colour matching: source frame + reference -> Pre-Balance values + Film Match LUT.

Working domain for the LUT = Rec.709 display-encoded values AFTER `[PW] 01 CST In`
and `[PW] 02 Pre-Balance` (exactly what layer 03 receives in After Effects).
Matching happens in OKLab, in two stages:
  1. Base (v1): L quantile (CDF) mapping, monotone + slope-limited, blended 85 %;
     a, b per-tone-band mean shift + global 2x2 Monge-Kantorovich covariance map.
  2. Residual (v2): sliced optimal transport (iterative distribution transfer) from the base
     output to the reference, turned into a smooth, confidence-weighted displacement field on a
     coarse OKLab grid. It moves each hue family to where the reference keeps that colour
     (green -> teal while red -> orange), falls back to the base where the footage has no data.
  * skin       : optional separate transfer for skin vs surroundings, and/or hue lock.
  * highlights : bright near-neutral colours take only the reference's own near-white tint
                 (capped, never pink/green), so split-toning carries without tinting skies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import colorspace as cs
from . import lut as lutmod
from . import skin as skinmod

TONE_WEIGHT = 0.88702
BAND_CENTERS = np.array([0.2, 0.5, 0.8])
BAND_WIDTH = 0.172
MIN_SAMPLES = 200
PROTECT_AMOUNT = 0.96
SKIN_GRID_SIGMA = 1.13    # LUT nodes: skin/environment switch spread over several cells (anti-banding)
SKIN_TONE_BLEND = 0.25026 # v4.1: blend of t_skin's own L curve vs unbiased global frame tone curve
HIGHLIGHT_NEUTRAL = 0.9       # share of the a/b shift removed from bright, near-neutral colours
WB_MAX_GAIN, WB_MIN_GAIN = 1.33, 0.75
HEADROOM = 0.98               # Pre-Balance may not push the 99.5th percentile above this
MAX_SAMPLES = 120000
# v4 Architecture Toggle Flags (for head-to-head ablation & bake-off)
USE_ZONE_COV = True           # H1: 3-zone luminance-stratified 2x2 covariance
ZONE_COV_SHRINK = 1400.0
USE_MULTISCALE_OT = True      # H1: coarse 13^3 + fine 25^3 multi-scale sliced OT
USE_INTENT_ADAPT = True       # H2: reference-intent adaptation + monochrome skin relaxation + kind-aware
USE_CUSP_GAMUT = True         # H4: lightness/cusp-aware perceptual gamut compression
USE_LUT_REG = True            # H4: 3D LUT steep-cell & monotonicity anti-banding regularizer
# Residual distribution transfer (v2 -> v3 -> v4)
OT_SAMPLES = 36000
OT_ITERATIONS = 52
OT_SCALE = np.array([1.35, 2.0, 2.0])    # stronger L weight prevents cross-zone bleed; a/b weight keeps hue sharp
OT_AMOUNT = 0.99                         # share of the residual applied where data is dense
OT_L_SHARE = 0.80                        # residual lightness share (balances softer base tone weight)
OT_MAX_AB, OT_MAX_L = 0.103, 0.05        # smooth caps on the residual
OT_NEUTRAL_AB, OT_CHROMA_GAIN = 0.015, 0.776  # a/b residual <= 0.015 + 0.776 x chroma: OT may rotate hue
                                              # families but never paints near-neutrals (pink skies)
GRID_N = 17
GRID_COARSE = 13
GRID_FINE = 25
GRID_AB = 0.32                           # grid spans a, b in [-0.32, 0.32], L in [0, 1]
GRID_SIGMA = 1.2                         # blur of the displacement field, in grid cells
GRID_SIGMA_COARSE = 1.25
GRID_SIGMA_FINE = 1.15
FINE_OT_SHARE = 0.55
CONF_K = 4.72                            # samples per (blurred) cell for ~50 % confidence
CONF_K_FINE = 6.0
# Reference-intent adaptation (H2 -> v4.1)
MONO_RELAX_HI = 0.021                    # ref p90 chroma above this: full skin chroma protection
MONO_RELAX_LO = 0.007                    # ref p90 chroma below this: full monochrome skin chroma relaxation
DESAT_FLOOR_MIN = 0.08801                # min covariance eigenvalue for monochrome/bleach-bypass refs
DESAT_NEUTRAL_DAMP = 0.50                # v4.1: damp raw input chroma retention in neutral_tints on desaturated refs
DESAT_ENV_PULL = 0.98                    # v4.1: smooth non-skin chroma-spread compression toward ref tint on desaturated refs
DESAT_CEIL_MULT = 1.31763                # v4.1: multiplier on ref p90_c for non-skin chroma-spread knee
DESAT_SKIN_RELAX = 0.13493               # v4.1: mild natural skin chroma floor relaxation on strongly desaturated refs
TONE_SMOOTH_SIGMA = 0.0                  # reserved for swatch_only; film_still/palette_card use gap damping
# Neutral axis (greys / whites follow the reference's own greys per tone band = split toning)
NEUTRAL_C = 0.06                         # "near neutral" chroma in the reference / source statistics
NEUTRAL_W = (0.02, 0.06)                 # input chroma where the neutral rule fades out
NEUTRAL_MIN_SHARE = 0.03                 # band needs this share of near-neutral pixels to trust its tint
NEUTRAL_FALLBACK = 0.3                   # else: this share of the band's mean shift
NEUTRAL_TINT_MAX = (0.03845, 0.04075, 0.01496)  # shadow / mid / highlight caps (clean highlights)
HL_TINT_MAX = 0.01496
# Palette Card swatches as key-colour anchors (Opsi 3 -> calibrated v4.1, radius kept safe for neutrals)
ANCHOR_AMOUNT = 0.72                     # share of the way a footage colour family moves to its swatch
ANCHOR_RADIUS = 0.112                    # a swatch only claims a family already this close (OKLab)
ANCHOR_SIGMA = 0.045                     # reach of each anchor around its family centre
ANCHOR_K = 8
ANCHOR_SOFT = 0.03                       # softmin width when several swatches are near one family
SKIN_WB_MAX_DEG = 3.0                    # Protect skin: Pre-Balance may turn skin hue at most this much
# Selective neutral cast removal + clean highlight roll-off (Fase 1 -> calibrated v3)
NEUTRAL_CAST_MAX_C = 0.09                # detect ambient cast among non-skin pixels below this chroma
NEUTRAL_CAST_SIGMA = 0.045               # chroma weighting when estimating ambient room cast
NEUTRAL_CAST_STRENGTH = 0.67677          # share of detected non-skin room cast removed inside LUT
NEUTRAL_CAST_CAP = 0.06                  # max OKLab magnitude of selective neutral cast removal
NEUTRAL_CAST_FADE = (0.045, 0.11)        # input chroma where selective cast removal fades out
HL_CAST_CLEAN = 0.92                     # share of bright non-skin source cast stripped before safe ref tint
HL_SPEC_ROLLOFF = 0.92326                # soft-knee chroma roll-off on NON-SKIN bright pink/magenta glare only
HL_SPEC_CEIL = 0.014                     # target OKLab chroma ceiling for non-skin bright pink/magenta glare
HL_L_RANGE = (0.68, 0.88)                # lightness ramp for highlight neutrality
HL_C_RANGE = (0.03, 0.08)                # chroma fade-out for highlight neutrality
# Healthy Skin Corridor (OKLab hue deg across Fitzpatrick I..VI: ~38..60 deg)
SKIN_CORRIDOR = (38.0, 60.0)             # healthy skin inside this range stays hue-locked (<= 5 deg)
SKIN_CORRIDOR_CENTER = 51.5              # v4.1: neutral healthy target centre when recovering cast-damaged skin
SKIN_REC_COMPRESS = 0.65                 # v4.1: gentle hue-variance compression toward target during cast recovery only
SKIN_RECOVERY_MAX_DEG = 38.0             # max LUT hue rotation for severely cast-damaged skin (e.g. clip4 14 deg)
SKIN_RECOVERY_HUE_SIGMA = 28.0           # smooth Gaussian hue falloff (deg) across shadows..highlights (anti-banding)


# ------------------------------------------------------------------ transfer
def _band_weights(L):
    w = np.exp(-0.5 * ((L[:, None] - BAND_CENTERS[None]) / BAND_WIDTH) ** 2)
    return w / w.sum(axis=1, keepdims=True)


def _sqrtm_psd(m):
    vals, vecs = np.linalg.eigh((m + m.T) / 2)
    return (vecs * np.sqrt(np.maximum(vals, 1e-12))) @ vecs.T


@dataclass
class ReferenceIntent:
    p50_c: float
    p90_c: float
    monochrome_score: float   # 0 = colorful, 1 = pure monochrome/B&W
    desat_score: float        # 0 = normal/vivid, 1 = strongly desaturated
    l_med: float
    l_p05: float
    l_p95: float
    split_strength: float
    ref_kind: str = "film_still"


def analyze_intent(tgt_lab: np.ndarray, ref_kind: str = "film_still") -> ReferenceIntent:
    c = np.hypot(tgt_lab[:, 1], tgt_lab[:, 2])
    p50_c = float(np.percentile(c, 50))
    p90_c = float(np.percentile(c, 90))
    mono = float(skinmod.smoothstep(MONO_RELAX_HI, MONO_RELAX_LO, p90_c))
    desat = float(skinmod.smoothstep(0.050, 0.018, p90_c))
    l_p05, l_med, l_p95 = [float(v) for v in np.percentile(tgt_lab[:, 0], [5, 50, 95])]
    lo = tgt_lab[tgt_lab[:, 0] < np.percentile(tgt_lab[:, 0], 33), 1:]
    hi = tgt_lab[tgt_lab[:, 0] > np.percentile(tgt_lab[:, 0], 67), 1:]
    split = float(np.linalg.norm(lo.mean(0) - hi.mean(0))) if (len(lo) > 10 and len(hi) > 10) else 0.0
    return ReferenceIntent(p50_c, p90_c, mono, desat, l_med, l_p05, l_p95, split, ref_kind)


@dataclass
class Transfer:
    lx: np.ndarray
    ly: np.ndarray
    src_means: np.ndarray   # 3 bands x 2
    tgt_means: np.ndarray
    ab_matrix: np.ndarray   # 2x2 global
    field: np.ndarray | None = None        # coarse or single residual displacement
    neutral_tints: np.ndarray | None = None   # 3 bands x 2: a/b the near-neutral colours move by
    ab_matrices: np.ndarray | None = None  # optional 3 x 2 x 2 luminance-stratified covariance (H1)
    field_fine: np.ndarray | None = None   # optional GRID_FINE^3 x 3 fine residual (H1)
    neutral_src_means: np.ndarray | None = None  # v4.1: 3 bands x 2 source near-neutral means
    neutral_tgt_means: np.ndarray | None = None  # v4.1: 3 bands x 2 capped target near-neutral means
    desat_score: float = 0.0               # v4.1: reference desaturation intent (0=vivid, 1=pale/mono)
    desat_ceil: float | None = None        # v4.1: non-skin chroma-spread knee around ref band tint

    def apply_base(self, lab):
        lab = np.asarray(lab, dtype=np.float64)
        out = np.empty_like(lab)
        L = np.interp(lab[:, 0], self.lx, self.ly)
        out[:, 0] = L
        w_src = _band_weights(lab[:, 0])
        w_tgt = _band_weights(L)
        mt = w_tgt @ self.tgt_means
        if self.ab_matrices is not None:
            ab = np.zeros_like(lab[:, 1:])
            for k in range(3):
                ab += w_src[:, k:k + 1] * ((lab[:, 1:] - self.src_means[k]) @ self.ab_matrices[k].T)
            out[:, 1:] = ab + mt
        else:
            ms = w_src @ self.src_means
            out[:, 1:] = (lab[:, 1:] - ms) @ self.ab_matrix.T + mt
        return out

    def apply(self, lab):
        lab = np.asarray(lab, dtype=np.float64)
        out = self.apply_base(lab)
        chroma_in = np.hypot(lab[:, 1], lab[:, 2])
        if self.field is not None:
            r = _sample_field(self.field, out)
            if self.field_fine is not None:
                r = r + FINE_OT_SHARE * _sample_field(self.field_fine, out)
            r[:, 1:] = _soft_cap(r[:, 1:], OT_NEUTRAL_AB + OT_CHROMA_GAIN * chroma_in[:, None])
            out = out + r
        if self.neutral_tints is not None:
            # Greys keep their own a/b plus the reference's grey tint for their tone band;
            # on desaturated/pale references, damp raw input chroma retention so muted colours obey the look.
            w = (1 - skinmod.smoothstep(NEUTRAL_W[0], NEUTRAL_W[1], chroma_in))[:, None]
            bw = _band_weights(out[:, 0])
            if USE_INTENT_ADAPT and self.desat_score > 1e-4 and self.neutral_src_means is not None:
                keep = 1.0 - DESAT_NEUTRAL_DAMP * self.desat_score
                neutral_ab = (bw @ self.neutral_tgt_means) + keep * (lab[:, 1:] - (bw @ self.neutral_src_means))
            else:
                neutral_ab = lab[:, 1:] + (bw @ self.neutral_tints)
            out[:, 1:] = (1 - w) * out[:, 1:] + w * neutral_ab
        if USE_INTENT_ADAPT and self.desat_score > 1e-4 and self.desat_ceil is not None:
            # Smooth C-infinity chroma-spread compression toward the reference's own cool/warm band tint.
            mt = _band_weights(out[:, 0]) @ self.tgt_means
            dev = out[:, 1:] - mt
            d = np.hypot(dev[:, 0], dev[:, 1])
            ceil = max(0.003, self.desat_ceil)
            d_comp = ceil * np.tanh(d / ceil)
            scale = np.where(d > 1e-9, d_comp / np.maximum(d, 1e-9), 1.0)
            w_d = DESAT_ENV_PULL * self.desat_score
            out[:, 1:] = mt + ((1.0 - w_d) + w_d * scale)[:, None] * dev
        return out

    @staticmethod
    def identity():
        return Transfer(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.zeros((3, 2)), np.zeros((3, 2)), np.eye(2))


# ------------------------------------------------------------------ residual distribution transfer
def _grid_coords(lab, grid_n=None):
    n = GRID_N if grid_n is None else grid_n
    g = np.empty_like(lab)
    g[:, 0] = lab[:, 0] * (n - 1)
    g[:, 1:] = (lab[:, 1:] + GRID_AB) / (2 * GRID_AB) * (n - 1)
    return np.clip(g, 0, n - 1)


def _sample_field(field, lab):
    """Trilinear lookup of an N^3 x C field at OKLab points."""
    n = field.shape[0]
    g = _grid_coords(lab, n)
    i0 = np.minimum(np.floor(g).astype(int), n - 2)
    f = g - i0
    out = np.zeros((len(lab), field.shape[-1]))
    for dl in (0, 1):
        for da in (0, 1):
            for db in (0, 1):
                w = ((f[:, 0] if dl else 1 - f[:, 0]) * (f[:, 1] if da else 1 - f[:, 1])
                     * (f[:, 2] if db else 1 - f[:, 2]))
                out += w[:, None] * field[i0[:, 0] + dl, i0[:, 1] + da, i0[:, 2] + db]
    return out


def _blur3(vol, sigma=None):
    """Separable Gaussian blur of a (n, n, n, C) grid with edge renormalisation (done by the caller)."""
    if sigma is None:
        sigma = GRID_SIGMA
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    n = vol.shape[0]
    m = np.zeros((n, n))
    for i in range(n):
        for j, kv in zip(range(i - r, i + r + 1), k):
            if 0 <= j < n:
                m[i, j] = kv
    for ax in range(3):
        vol = np.moveaxis(np.tensordot(m, vol, axes=([1], [ax])), 0, ax)
    return vol


def _idt(x, t, iterations=OT_ITERATIONS, seed=0):
    """Sliced optimal transport (Pitie iterative distribution transfer): x moves onto t's distribution."""
    rng = np.random.default_rng(seed)
    x = x * OT_SCALE
    t = t * OT_SCALE
    t_sorted_q = np.linspace(0, 1, len(t))
    for _ in range(iterations):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        px, pt = x @ q, t @ q
        moved = np.empty_like(px)
        for k in range(3):
            ranks = np.empty(len(px))
            ranks[np.argsort(px[:, k], kind="stable")] = np.linspace(0, 1, len(px))
            moved[:, k] = np.interp(ranks, t_sorted_q, np.sort(pt[:, k]))
        x = x + (moved - px) @ q.T
    return x / OT_SCALE


def _soft_cap(v, limit):
    """Scale vectors so their length smoothly saturates at `limit` (scalar or per-row)."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.where(norm > 1e-12, limit * np.tanh(norm / limit) / np.maximum(norm, 1e-12), 1.0)


def _splat_field(x, d, grid_n, sigma, conf_k, amount, max_ab, max_l):
    idx = np.clip(np.round(_grid_coords(x, grid_n)).astype(int), 0, grid_n - 1)
    acc = np.zeros((grid_n, grid_n, grid_n, 4))
    np.add.at(acc, (idx[:, 0], idx[:, 1], idx[:, 2]), np.column_stack([d, np.ones(len(d))]))
    acc = _blur3(acc, sigma)
    cnt = acc[..., 3:]
    mean_d = acc[..., :3] / np.maximum(cnt, 1e-9)
    conf = cnt / (cnt + conf_k * len(x) / 16000.0)
    field = mean_d * conf * amount
    field[..., 1:] = _soft_cap(field[..., 1:], max_ab)
    field[..., :1] = max_l * np.tanh(field[..., :1] / max(max_l, 1e-6))
    return field


def _residual_field(base_out, tgt_lab):
    """Smooth OKLab displacement that carries base_out onto the reference distribution.
    Returns (field_coarse, field_fine_or_None)."""
    x = _subsample(base_out, OT_SAMPLES, seed=1)
    t = _subsample(tgt_lab, OT_SAMPLES, seed=2)
    d = _idt(x, t) - x
    d[:, 0] *= OT_L_SHARE
    if USE_MULTISCALE_OT:
        coarse = _splat_field(x, d, GRID_COARSE, GRID_SIGMA_COARSE, CONF_K, OT_AMOUNT, OT_MAX_AB, OT_MAX_L)
        d_res = d - _sample_field(coarse, x)
        fine = _splat_field(x, d_res, GRID_FINE, GRID_SIGMA_FINE, CONF_K_FINE, OT_AMOUNT,
                            OT_MAX_AB * 0.65, OT_MAX_L * 0.65)
        return coarse, fine
    single = _splat_field(x, d, GRID_N, GRID_SIGMA, CONF_K, OT_AMOUNT, OT_MAX_AB, OT_MAX_L)
    return single, None


def _smooth_1d(y, sigma):
    if sigma <= 0.1:
        return y
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    yp = np.pad(y, r, mode="edge")
    return np.convolve(yp, k, mode="valid")


def _tone_curve(src_L, tgt_L, intent: ReferenceIntent | None = None):
    if USE_INTENT_ADAPT and intent is not None and intent.ref_kind == "swatch_only":
        # Swatch-only references have 5-10 flat blocks: use a smooth 3-point parametric curve
        # instead of a noisy quantile staircase.
        s05, s50, s95 = [float(v) for v in np.percentile(src_L, [5, 50, 95])]
        t05, t50, t95 = intent.l_p05, intent.l_med, intent.l_p95
        xs = np.array([0.0, max(0.02, s05), np.clip(s50, 0.1, 0.9), min(0.98, s95), 1.0])
        ys = np.array([max(0.0, t05 - s05), t05, t50, t95, min(1.0, t95 + (1.0 - s95))])
        xs, idx = np.unique(xs, return_index=True)
        ys = np.maximum.accumulate(np.clip(ys[idx], 0.0, 1.0))
        y = xs + (0.45 * TONE_WEIGHT) * (ys - xs)
        return _limit_code_slope(xs, np.maximum.accumulate(y), smooth_sigma=2.5)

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
    return _limit_code_slope(x, np.maximum.accumulate(y), smooth_sigma=TONE_SMOOTH_SIGMA)


CODE_SLOPE = (0.3, 4.0)   # tone-curve slope limits measured on the grey axis in display code values


def _grey_L(code):
    return np.cbrt(cs.rec709_inverse_oetf(code))        # OKLab L of a neutral display value


def _grey_code(L):
    return cs.rec709_oetf(np.clip(L, 0, 1) ** 3)


def _limit_code_slope(x, y, smooth_sigma=0.0):
    """The same L curve, re-limited where the picture lives: display code values.

    Near black a small L lift is a huge code-value stretch (lifted film blacks gave ~9x: noise and
    banding in shadows). Re-sampled densely in code space and slope-clamped there."""
    c = np.linspace(0.0, 1.0, 129)
    lc = _grey_L(c)
    yc = _grey_code(np.interp(lc, x, y))
    if smooth_sigma > 0.1:
        yc = _smooth_1d(yc, smooth_sigma)
    dc = np.diff(c)
    for _ in range(6):
        d = np.clip(np.diff(yc), CODE_SLOPE[0] * dc, CODE_SLOPE[1] * dc)
        yc = np.concatenate([[yc[0]], yc[0] + np.cumsum(d)])
    yc = np.maximum.accumulate(np.clip(yc, 0, 1))
    return lc, _grey_L(yc)


def _mk_cov_map(cs_m, ct_m, cov_min, cov_max=1.8):
    s_half = _sqrtm_psd(cs_m)
    s_inv = np.linalg.inv(s_half)
    T = s_inv @ _sqrtm_psd(s_half @ ct_m @ s_half) @ s_inv
    vals, vecs = np.linalg.eigh((T + T.T) / 2)
    return (vecs * np.clip(vals, cov_min, cov_max)) @ vecs.T


def fit_transfer(src_lab, tgt_lab, intent: ReferenceIntent | None = None,
                 tone_curve: tuple[np.ndarray, np.ndarray] | None = None,
                 apply_desat_ceil: bool = True) -> Transfer:
    if len(src_lab) < MIN_SAMPLES or len(tgt_lab) < MIN_SAMPLES:
        return Transfer.identity()
    cov_min = 0.5
    if USE_INTENT_ADAPT and intent is not None:
        cov_min = 0.50 * (1.0 - (1.0 - DESAT_FLOOR_MIN / 0.50) * intent.desat_score)
    lx, ly = _tone_curve(src_lab[:, 0], tgt_lab[:, 0], intent=intent) if tone_curve is None else tone_curve
    w_src_orig = _band_weights(src_lab[:, 0])
    ws = _band_weights(np.interp(src_lab[:, 0], lx, ly))
    wt = _band_weights(tgt_lab[:, 0])
    src_means = (ws.T @ src_lab[:, 1:]) / (ws.sum(axis=0)[:, None] + 1e-9)
    tgt_means = (wt.T @ tgt_lab[:, 1:]) / (wt.sum(axis=0)[:, None] + 1e-9)
    src_c = src_lab[:, 1:] - w_src_orig @ src_means
    tgt_c = tgt_lab[:, 1:] - wt @ tgt_means
    cs_ = np.cov(src_c.T) + np.eye(2) * 1e-5
    ct = np.cov(tgt_c.T) + np.eye(2) * 1e-5
    T = _mk_cov_map(cs_, ct, cov_min)

    ab_matrices = None
    if USE_ZONE_COV:
        ab_matrices = np.empty((3, 2, 2), dtype=np.float64)
        for k in range(3):
            wk_s = w_src_orig[:, k]
            wk_t = wt[:, k]
            sum_s, sum_t = float(wk_s.sum()), float(wk_t.sum())
            ds = src_lab[:, 1:] - src_means[k]
            dt = tgt_lab[:, 1:] - tgt_means[k]
            cs_k = ((ds * wk_s[:, None]).T @ ds) / max(sum_s, 1e-9) + np.eye(2) * 1e-5
            ct_k = ((dt * wk_t[:, None]).T @ dt) / max(sum_t, 1e-9) + np.eye(2) * 1e-5
            a_s = sum_s / (sum_s + ZONE_COV_SHRINK)
            a_t = sum_t / (sum_t + ZONE_COV_SHRINK)
            cs_blend = a_s * cs_k + (1.0 - a_s) * cs_
            ct_blend = a_t * ct_k + (1.0 - a_t) * ct
            ab_matrices[k] = _mk_cov_map(cs_blend, ct_blend, cov_min)

    tr = Transfer(lx, ly, src_means, tgt_means, T, ab_matrices=ab_matrices)
    tr.field, tr.field_fine = _residual_field(tr.apply_base(src_lab), tgt_lab)
    tints, n_src, n_tgt = _neutral_tints_ext(src_lab, tgt_lab, ws, wt, tgt_means - src_means)
    tr.neutral_tints = tints
    tr.neutral_src_means = n_src
    tr.neutral_tgt_means = n_tgt
    tr.desat_score = intent.desat_score if intent is not None else 0.0
    tr.desat_ceil = (DESAT_CEIL_MULT * intent.p90_c) if (apply_desat_ceil and intent is not None) else None
    return tr


def _neutral_tints_ext(src_lab, tgt_lab, ws, wt, band_shift):
    """Per tone band: (tints, src_means, tgt_means) for near-neutral colours (capped, gated)."""
    ns = np.hypot(src_lab[:, 1], src_lab[:, 2]) < NEUTRAL_C
    nt = np.hypot(tgt_lab[:, 1], tgt_lab[:, 2]) < NEUTRAL_C
    tints = np.zeros((3, 2))
    src_ms = np.zeros((3, 2))
    tgt_ms = np.zeros((3, 2))
    for k in range(3):
        ws_k, wt_k = ws[:, k] * ns, wt[:, k] * nt
        if ws_k.sum() >= NEUTRAL_MIN_SHARE * ws[:, k].sum() and wt_k.sum() >= NEUTRAL_MIN_SHARE * wt[:, k].sum():
            src_m = (ws_k @ src_lab[:, 1:]) / ws_k.sum()
            tgt_m = (wt_k @ tgt_lab[:, 1:]) / wt_k.sum()
            if k == 2:
                # Gate the TARGET highlight colour, not the delta, so cancelling a pink/magenta
                # source cast (green delta) is never damped while pink/green target tints are blocked.
                tgt_m = _gate_highlight_hue(tgt_m)
            d = tgt_m - src_m
            c = np.hypot(*d)
            tints[k] = d * min(1.0, NEUTRAL_TINT_MAX[k] / c) if c > 1e-9 else 0.0
            src_ms[k] = src_m
            tgt_ms[k] = src_m + tints[k]
        else:
            d = NEUTRAL_FALLBACK * band_shift[k]
            if k == 2:
                d = _gate_highlight_hue(d)
            c = np.hypot(*d)
            tints[k] = d * min(1.0, NEUTRAL_TINT_MAX[k] / c) if c > 1e-9 else 0.0
            tgt_ms[k] = tints[k]
    return tints, src_ms, tgt_ms


def _neutral_tints(src_lab, tgt_lab, ws, wt, band_shift):
    """Per tone band: a/b offset from the source's greys to the reference's greys (capped, gated)."""
    return _neutral_tints_ext(src_lab, tgt_lab, ws, wt, band_shift)[0]


# ------------------------------------------------------------------ skin ops
def _ang_diff(target_deg, src_deg):
    """Signed shortest angle difference (target - src) in [-180, 180)."""
    return (target_deg - src_deg + 180.0) % 360.0 - 180.0


def _cluster_shift_deg(h_src: float, tgt_lab: np.ndarray, tgt_skin_mask: np.ndarray | None) -> float:
    lo, hi = SKIN_CORRIDOR
    if lo <= h_src <= hi:
        return 0.0
    d_lo = abs(_ang_diff(lo, h_src))
    d_hi = abs(_ang_diff(hi, h_src))
    out_dist = min(d_lo, d_hi)
    ramp = float(skinmod.smoothstep(0.0, 10.0, out_dist))
    if ramp <= 1e-4:
        return 0.0

    mid = (tgt_lab[:, 0] > 0.25) & (tgt_lab[:, 0] < 0.78)
    b_mid = float(np.median(tgt_lab[mid, 2])) if mid.sum() >= 50 else 0.0
    h_mood = float(np.clip(SKIN_CORRIDOR_CENTER + 75.0 * b_mid, 44.0, 54.0))
    h_target = h_mood
    if tgt_skin_mask is not None and tgt_skin_mask.sum() >= MIN_SAMPLES:
        tm_mean = tgt_lab[tgt_skin_mask].mean(axis=0)
        h_ref = float(np.degrees(np.arctan2(tm_mean[2], tm_mean[1])))
        if lo <= h_ref <= hi:
            h_target = 0.5 * h_mood + 0.5 * float(np.clip(h_ref, 44.0, 54.0))

    delta = ramp * _ang_diff(h_target, h_src)
    return float(np.clip(delta, -SKIN_RECOVERY_MAX_DEG, SKIN_RECOVERY_MAX_DEG))


def skin_corridor_shift_deg(src_skin_model: skinmod.SkinModel | None, tgt_lab: np.ndarray,
                            tgt_skin_mask: np.ndarray | None) -> float:
    """Uniform OKLab hue recovery angle (deg) for cast-damaged skin outside the Healthy Skin Corridor."""
    if src_skin_model is None:
        return 0.0
    return _cluster_shift_deg(float(src_skin_model.hue_deg), tgt_lab, tgt_skin_mask)


def skin_cluster_recoveries(src_skin_model: skinmod.SkinModel | None, tgt_lab: np.ndarray,
                            tgt_skin_mask: np.ndarray | None) -> list[tuple[float, float]]:
    """Per-cluster (src_hue_deg, shift_deg) for multi-race frames so healthy faces stay locked
    while only cast-damaged clusters recover."""
    if src_skin_model is None or not getattr(src_skin_model, "clusters", None):
        return []
    out = []
    for m, _ in src_skin_model.clusters:
        h_i = float(np.degrees(np.arctan2(m[2], m[1])))
        sh = _cluster_shift_deg(h_i, tgt_lab, tgt_skin_mask)
        if abs(sh) > 0.1:
            out.append((h_i, sh))
    return out


def _skin_recovery_weight(lab, src_hue_deg: float):
    """Smooth Gaussian hue & chroma weight spanning shadow..highlight skin, zero on neutral/other-hue walls."""
    c = np.hypot(lab[:, 1], lab[:, 2])
    h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    dh = _ang_diff(h, src_hue_deg)
    w_hue = np.exp(-0.5 * (dh / SKIN_RECOVERY_HUE_SIGMA) ** 2)
    w_c = skinmod.smoothstep(0.010, 0.026, c) * (1.0 - skinmod.smoothstep(0.14, 0.22, c))
    w_l = skinmod.smoothstep(0.14, 0.28, lab[:, 0]) * (1.0 - skinmod.smoothstep(0.92, 0.98, lab[:, 0]))
    return w_hue * w_c * w_l


def _protect(lab_in, lab_out, hue_shift_deg=0.0, mono_relax: float = 0.0, src_hue_deg=None):
    """Keep the input hue (+ optional healthy-corridor recovery shift), limit chroma change, keep matched L.
    When mono_relax > 0 (monochrome/B&W or desaturated reference), relax the chroma floor proportionally.
    When src_hue_deg is provided during cast recovery, gently compress hue spread toward the recovered target."""
    out = lab_out.copy()
    c_in = np.hypot(lab_in[:, 1], lab_in[:, 2])
    c_out = np.hypot(lab_out[:, 1], lab_out[:, 2])
    c_min = (1.0 - np.clip(mono_relax, 0.0, 1.0)) * 0.90 * c_in
    c = np.clip(c_out, c_min, 1.15 * c_in)
    h_in_deg = np.degrees(np.arctan2(lab_in[:, 2], lab_in[:, 1]))
    if src_hue_deg is not None and SKIN_REC_COMPRESS > 0:
        has_sh = np.abs(hue_shift_deg) > 0.1
        dh = _ang_diff(h_in_deg, src_hue_deg)
        h_deg = np.where(has_sh, (src_hue_deg + hue_shift_deg) + (1.0 - SKIN_REC_COMPRESS) * dh,
                         h_in_deg + hue_shift_deg)
    else:
        h_deg = h_in_deg + hue_shift_deg
    h = np.radians(h_deg)
    out[:, 1], out[:, 2] = c * np.cos(h), c * np.sin(h)
    return out


def _hue_keep_transfer(env: Transfer, mono_relax: float = 0.0) -> Transfer:
    """Tone from the environment match, colour untouched (skin target missing),
    except proportional chroma relaxation when the reference is monochrome/B&W."""
    scale = 1.0 - 0.90 * float(np.clip(mono_relax, 0.0, 1.0))
    return Transfer(env.lx, env.ly, np.zeros((3, 2)), np.zeros((3, 2)), np.eye(2) * scale)


# ------------------------------------------------------------------ model
@dataclass
class GradeModel:
    """Everything needed to evaluate the Film Match on any OKLab colour."""
    t_all: Transfer | None        # None when Separate skin fits t_env / t_skin instead
    t_env: Transfer | None
    t_skin: Transfer | None
    skin_model: skinmod.SkinModel | None
    separate: bool
    protect: bool
    hl_tint: np.ndarray = None   # safe target near-white tint (from reference, hue-gated + capped)
    anchors: tuple | None = None  # (centres Kx3, deltas Kx3) in OKLab: swatch pulls on colour families
    neutral_cast: np.ndarray | None = None  # ambient non-skin room cast (a, b) removed selectively
    spec_l0: float = 0.68        # exposure-adapted bright-highlight onset in pre-balanced OKLab L
    skin_recovery_deg: float = 0.0  # smooth healthy-corridor hue recovery for cast-damaged skin (0 when healthy)
    mono_relax: float = 0.0      # H2+H3: proportional skin chroma relaxation on monochrome/B&W references
    cluster_recoveries: list | None = None  # H3: per-cluster [(hue_deg, shift_deg), ...]
    desat_relax: float = 0.0     # v4.1: mild natural skin chroma softening on strongly desaturated refs

    def apply(self, lab, skin_w=None):
        """skin_w: optional precomputed skin membership (bake_lut passes a grid-smoothed one)."""
        lab = np.asarray(lab, dtype=np.float64)
        if self.skin_model is not None and skin_w is None:
            skin_w = self.skin_model.membership(lab)
        skin_guard = skinmod.smoothstep(0.05, 0.55, skin_w) if self.skin_model is not None else np.zeros(len(lab))
        if self.skin_model is not None and self.cluster_recoveries:
            w_num = np.zeros(len(lab))
            w_src_num = np.zeros(len(lab))
            w_den = np.zeros(len(lab))
            rec_w = np.zeros(len(lab))
            for h_c, sh_c in self.cluster_recoveries:
                wc = _skin_recovery_weight(lab, h_c)
                rec_w = np.maximum(rec_w, wc)
                w_num += wc * sh_c
                w_src_num += wc * h_c
                w_den += wc
            eff_shift = np.where(w_den > 1e-6, w_num / np.maximum(w_den, 1e-6), 0.0)
            eff_src_hue = np.where(w_den > 1e-6, w_src_num / np.maximum(w_den, 1e-6), 0.0)
            has_rec = True
        elif self.skin_model is not None and abs(self.skin_recovery_deg) > 0.1:
            rec_w = _skin_recovery_weight(lab, self.skin_model.hue_deg)
            eff_shift = self.skin_recovery_deg
            eff_src_hue = self.skin_model.hue_deg
            has_rec = True
        else:
            rec_w = np.zeros(len(lab))
            eff_shift = 0.0
            eff_src_hue = None
            has_rec = False
        full_skin_guard = np.maximum(skin_guard, rec_w)

        # Selective neutral cast removal on non-skin near-neutral room colours only.
        lab_work = _remove_neutral_cast(lab, full_skin_guard, self.neutral_cast)

        if self.separate and self.skin_model is not None:
            w = skin_w[:, None]
            out = (1 - w) * self.t_env.apply(lab_work) + w * self.t_skin.apply(lab)
        else:
            out = self.t_all.apply(lab_work)
        if self.anchors is not None:
            out = out + _anchor_shift(self.anchors, out, np.hypot(lab_work[:, 1], lab_work[:, 2]))

        # Highlight neutrality for non-skin bright near-neutrals (sky, white walls, practicals):
        # strips residual source cast before applying the safe, hue-gated reference highlight tint.
        # Runs strictly on non-skin (1 - full_skin_guard) so hl_tint never twists or desaturates skin.
        w_hl = HIGHLIGHT_NEUTRAL * highlight_weight(lab_work) * (1.0 - full_skin_guard)
        tint = np.zeros(2) if self.hl_tint is None else self.hl_tint
        clean_hl = (1.0 - HL_CAST_CLEAN) * lab_work[:, 1:] + tint[None, :]
        out[:, 1:] = (1.0 - w_hl[:, None]) * out[:, 1:] + w_hl[:, None] * clean_hl

        if self.protect and self.skin_model is not None:
            # Healthy skin: locked tightly to input hue via skin_w.
            # Cast-damaged skin: uniform smooth hue recovery across shadows, midtones and highlights.
            w_base = skinmod.smoothstep(0.05, 0.55, skin_w)
            w_eff = np.maximum(w_base, rec_w) if has_rec else w_base
            w = PROTECT_AMOUNT * w_eff[:, None]
            eff_relax = max(self.mono_relax, self.desat_relax)
            out = (1 - w) * out + w * _protect(lab, out, hue_shift_deg=eff_shift, mono_relax=eff_relax,
                                               src_hue_deg=eff_src_hue if has_rec else None)

        # Non-skin bright highlight pink/magenta glare guard (skies/walls ONLY; never touches skin
        # highlights so forehead/cheek speculars stay natural and never turn grey/metallic).
        if HL_SPEC_ROLLOFF > 0:
            c_in = np.hypot(lab[:, 1], lab[:, 2])
            c_out = np.hypot(out[:, 1], out[:, 2])
            sat_in = c_in / np.maximum(lab[:, 0], 0.25)
            spec_w = (skinmod.smoothstep(self.spec_l0, self.spec_l0 + 0.08, lab[:, 0])
                      * (1.0 - skinmod.smoothstep(0.065, 0.115, sat_in))
                      * (1.0 - full_skin_guard))
            pink_excess = (skinmod.smoothstep(0.012, 0.022, out[:, 1])
                           * skinmod.smoothstep(-0.004, 0.009, out[:, 1] - out[:, 2]))
            w_roll = HL_SPEC_ROLLOFF * spec_w * pink_excess
            knee = HL_SPEC_CEIL * 0.60
            span = max(HL_SPEC_CEIL - knee, 1e-4)
            u = np.maximum(c_out - knee, 0.0)
            c_soft = np.where(c_out > knee, knee + span * np.tanh(u / (span * 2.2)), c_out)
            c_new = (1.0 - w_roll) * c_out + w_roll * c_soft
            scale = np.where(c_out > 1e-9, c_new / np.maximum(c_out, 1e-9), 1.0)
            out[:, 1:] = out[:, 1:] * scale[:, None]
        return out


def highlight_weight(lab):
    """1 for bright (L > 0.88), near-neutral (chroma < 0.03) colours, fading out by L 0.68 / chroma 0.08."""
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    return (skinmod.smoothstep(HL_L_RANGE[0], HL_L_RANGE[1], lab[:, 0])
            * (1 - skinmod.smoothstep(HL_C_RANGE[0], HL_C_RANGE[1], chroma)))


def _near_white(lab):
    return (lab[:, 0] > 0.75) & (np.hypot(lab[:, 1], lab[:, 2]) < 0.06)


def _gate_highlight_hue(ab):
    """Cream / cool / blue highlight tints pass; pink, magenta and harsh green tints are damped."""
    ab = np.asarray(ab, dtype=np.float64).copy()
    hue = float(np.degrees(np.arctan2(ab[1], ab[0])))
    if 45 <= hue <= 108 or 185 <= hue <= 275 or -175 <= hue <= -85:
        return ab
    # Pink/magenta (a > 0, a > b) and harsh green get strongly damped so skies never turn pink.
    ab = ab * 0.18
    if ab[0] > 0.003 and ab[0] > ab[1]:
        ab[0] = min(ab[0], max(0.003, 0.65 * max(ab[1], 0.0)))
    return ab


def highlight_tint(src_lab, tgt_lab):
    """Safe reference near-white target tint, hue-gated off pink/green and capped."""
    s, t = _near_white(src_lab), _near_white(tgt_lab)
    if t.mean() < 0.005 or s.mean() < 0.002:
        return np.zeros(2)
    d = _gate_highlight_hue(np.median(tgt_lab[t, 1:], axis=0))
    c = np.hypot(*d)
    return d * min(1.0, HL_TINT_MAX / c) if c > 1e-9 else np.zeros(2)


def estimate_neutral_cast(src_lab, src_skin_mask):
    """Estimate ambient room colour cast (a, b) on non-skin near-neutral pixels.

    Returns zero when clean bright non-skin whites exist (proving neutral illumination, e.g. white sky
    above green foliage). Applied selectively to non-skin near-neutrals so skin hue stays untouched."""
    if NEUTRAL_CAST_STRENGTH <= 0:
        return np.zeros(2)
    sm = src_skin_mask.reshape(-1)
    chroma = np.hypot(src_lab[:, 1], src_lab[:, 2])
    cand = (~sm) & (src_lab[:, 0] > 0.22) & (src_lab[:, 0] < 0.94) & (chroma < NEUTRAL_CAST_MAX_C)
    if cand.mean() < 0.04:
        return np.zeros(2)
    ab = src_lab[cand, 1:]
    w = np.exp(-0.5 * (chroma[cand] / NEUTRAL_CAST_SIGMA) ** 2)
    cast = (w @ ab) / (w.sum() + 1e-9)
    cast_c = float(np.hypot(*cast))
    if cast_c < 0.006:
        return np.zeros(2)
    # Clean-white illuminant guard: neutral bright whites veto treating coloured foliage as a cast.
    bright = (~sm) & (src_lab[:, 0] > 0.78) & (chroma < 0.06)
    if bright.mean() >= 0.005:
        b_med = np.median(src_lab[bright, 1:], axis=0)
        b_c = float(np.hypot(*b_med))
        guard = float(skinmod.smoothstep(0.008, 0.022, b_c))
        if guard <= 1e-4 or (b_c > 0.015 and float(np.dot(cast, b_med)) <= 0.0):
            return np.zeros(2)
        cast = cast * guard
        cast_c = float(np.hypot(*cast))
    mag = min(cast_c * NEUTRAL_CAST_STRENGTH, NEUTRAL_CAST_CAP)
    return cast * (mag / max(cast_c, 1e-9))


def _remove_neutral_cast(lab, skin_guard, cast):
    if cast is None or np.hypot(*cast) <= 1e-6:
        return lab
    c_in = np.hypot(lab[:, 1], lab[:, 2])
    w_cast = ((1.0 - skinmod.smoothstep(NEUTRAL_CAST_FADE[0], NEUTRAL_CAST_FADE[1], c_in))
              * (1.0 - skin_guard)
              * skinmod.smoothstep(0.05, 0.18, lab[:, 0]))
    out = lab.copy()
    out[:, 1:] = lab[:, 1:] - w_cast[:, None] * cast[None, :]
    return out


def _subsample(x, n=MAX_SAMPLES, seed=0):
    if len(x) <= n:
        return x
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


def _anchor_shift(anchors, out, chroma_in):
    centres, deltas = anchors
    d2 = (((out[:, None, :] - centres[None]) * np.array([0.5, 1.0, 1.0])) ** 2).sum(-1)
    w = np.exp(-0.5 * d2 / ANCHOR_SIGMA ** 2)
    shift = (w @ deltas) / np.maximum(1.0, w.sum(axis=1, keepdims=True))
    shift[:, 1:] = _soft_cap(shift[:, 1:], OT_NEUTRAL_AB + OT_CHROMA_GAIN * chroma_in[:, None])
    return shift


def _swatch_anchors(model_out, swatches):
    """Pair each swatch with the nearest dominant colour family of the graded footage."""
    if not swatches or ANCHOR_AMOUNT <= 0:
        return None
    import cv2
    cv2.setRNGSeed(0)
    data = _subsample(model_out, 8000, seed=3).astype(np.float32)
    _, _, centres = cv2.kmeans(data, ANCHOR_K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4),
                               2, cv2.KMEANS_PP_CENTERS)
    centres = centres.astype(np.float64)
    sw = cs.display709_to_oklab(np.asarray(swatches, dtype=np.float64).reshape(-1, 3))
    # Soft assignment: hue/chroma weighted more strongly than L so key colours steer the right sector.
    w_scale = np.array([1.0, 1.0, 1.0])
    dist = np.linalg.norm((centres[:, None, :] - sw[None]) * w_scale, axis=-1)  # K x S
    w = np.exp(-0.5 * (dist / ANCHOR_SOFT) ** 2) * (dist < ANCHOR_RADIUS)
    keep = w.sum(axis=1) > 1e-6
    if not keep.any():
        return None
    target = (w[keep] @ sw) / w[keep].sum(axis=1, keepdims=True)
    deltas = (target - centres[keep]) * ANCHOR_AMOUNT
    deltas[:, 0] *= 0.65                                 # key colours steer hue/chroma more than tone
    return centres[keep], deltas


def build_model(src_rgb, src_skin_mask, src_skin_model, tgt_rgb, tgt_skin_mask, separate, protect,
                swatches=None, ref_kind: str = "film_still"):
    """src_rgb: HxWx3 display (pre-balanced). tgt_rgb: Nx3 or HxWx3 display. masks: same leading shape.
    swatches: optional Palette Card key colours (display RGB) used as anchors."""
    s = cs.display709_to_oklab(src_rgb.reshape(-1, 3))
    t = cs.display709_to_oklab(tgt_rgb.reshape(-1, 3))
    intent = analyze_intent(t, ref_kind=ref_kind)
    sm = src_skin_mask.reshape(-1)
    tm = tgt_skin_mask.reshape(-1) if tgt_skin_mask is not None else np.zeros(len(t), bool)
    neutral_cast = estimate_neutral_cast(s, sm)
    s_guard = (skinmod.smoothstep(0.05, 0.55, src_skin_model.membership(s))
               if src_skin_model is not None else np.zeros(len(s)))
    s_clean = _remove_neutral_cast(s, s_guard, neutral_cast)
    t_all = t_env = t_skin = None
    if separate and src_skin_model is not None:
        enough_env = (~sm).sum() >= MIN_SAMPLES and (~tm).sum() >= MIN_SAMPLES
        # v4.1: Unbiased whole-frame tone curve prevents bright-skin / dark-env quantile extrapolation (clip4).
        global_tc = _tone_curve(s[:, 0], t[:, 0], intent=intent)
        t_env = (fit_transfer(_subsample(s_clean[~sm]), _subsample(t[~tm]), intent=intent,
                              tone_curve=global_tc, apply_desat_ceil=True) if enough_env else None)
        if t_env is None:
            t_all = t_env = fit_transfer(_subsample(s_clean), _subsample(t), intent=intent,
                                         tone_curve=global_tc, apply_desat_ceil=True)
        if tm.sum() >= MIN_SAMPLES and sm.sum() >= MIN_SAMPLES:
            t_skin = fit_transfer(_subsample(s[sm]), _subsample(t[tm]), intent=intent, apply_desat_ceil=False)
            # Harmonise skin tone curve against global_tc to prevent LUT holes while preserving moody skin tone
            t_skin_ly_on_all = np.interp(global_tc[0], t_skin.lx, t_skin.ly)
            t_skin.lx = global_tc[0]
            t_skin.ly = np.maximum.accumulate((1.0 - SKIN_TONE_BLEND) * global_tc[1] + SKIN_TONE_BLEND * t_skin_ly_on_all)
            if t_skin.field is not None:
                t_skin.field[..., 0] *= SKIN_TONE_BLEND
            if t_skin.field_fine is not None:
                t_skin.field_fine[..., 0] *= SKIN_TONE_BLEND
        else:
            t_skin = _hue_keep_transfer(t_env, mono_relax=intent.monochrome_score if USE_INTENT_ADAPT else 0.0)
    else:
        t_all = fit_transfer(_subsample(s_clean), _subsample(t), intent=intent, apply_desat_ceil=True)
    spec_l0 = float(min(HL_L_RANGE[0], max(0.54, np.percentile(s[:, 0], 95) - 0.05)))
    cl_recs = skin_cluster_recoveries(src_skin_model, t, tm if tm.any() else None) if protect else []
    if cl_recs:
        rec_deg = max((sh for _, sh in cl_recs), key=abs)
    else:
        rec_deg = skin_corridor_shift_deg(src_skin_model, t, tm if tm.any() else None) if protect else 0.0
    mono_relax = intent.monochrome_score if USE_INTENT_ADAPT else 0.0
    desat_relax = (DESAT_SKIN_RELAX * intent.desat_score) if USE_INTENT_ADAPT else 0.0
    gm = GradeModel(t_all, t_env, t_skin, src_skin_model, separate, protect,
                    highlight_tint(s_clean, t), neutral_cast=neutral_cast, spec_l0=spec_l0,
                    skin_recovery_deg=rec_deg, mono_relax=mono_relax,
                    cluster_recoveries=cl_recs or None, desat_relax=desat_relax)
    if swatches:
        gm.anchors = _swatch_anchors(gm.apply(_subsample(s, 20000, seed=4)), swatches)
    return gm


# ------------------------------------------------------------------ LUT bake
GAMUT_SOFT = 0.731    # fallback isotropic relative chroma knee
GAMUT_SOFT_MID = 0.837  # H4: richer midtone knee (preserves vivid film colours)
GAMUT_SOFT_POLE = 0.60  # H4: softer knee near dark/bright Rec.709 cusps (anti-banding)
GAMUT_KMAX = 4.0
LUT_REG_SLOPE_THR = 3.52
LUT_REG_STRENGTH = 0.61
LUT_REG_ITERS = 4


def _boundary_scale(lab):
    """Largest chroma multiplier k <= GAMUT_KMAX that keeps (L, k a, k b) inside linear Rec.709."""
    lo, hi = np.zeros(len(lab)), np.full(len(lab), GAMUT_KMAX)
    for _ in range(18):
        mid = (lo + hi) / 2
        lin = cs.oklab_to_linear(np.column_stack([lab[:, 0], lab[:, 1] * mid, lab[:, 2] * mid]))
        ok = np.all((lin >= -1e-7) & (lin <= 1 + 1e-7), axis=1)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return lo


def _to_display_in_gamut(lab):
    """OKLab -> Rec.709 display with SOFT chroma compression at constant L and hue."""
    lab = np.asarray(lab, dtype=np.float64).copy()
    lab[:, 0] = np.clip(lab[:, 0], 0.0, 1.0)
    kb = _boundary_scale(lab)
    r = 1.0 / np.maximum(kb, 1e-9)              # no chroma possible (L at 0 or 1): r huge -> scale ~0
    if USE_CUSP_GAMUT:
        L = lab[:, 0]
        mid_w = skinmod.smoothstep(0.15, 0.35, L) * (1.0 - skinmod.smoothstep(0.70, 0.90, L))
        knee = GAMUT_SOFT_POLE + (GAMUT_SOFT_MID - GAMUT_SOFT_POLE) * mid_w
    else:
        knee = GAMUT_SOFT
    span = 1.0 - knee
    u = np.maximum(r - knee, 0.0)
    r2 = np.where(r > knee, knee + span * u / (u + span), r)
    scale = np.where(r > 1e-12, r2 / np.maximum(r, 1e-12), 1.0)
    lab[:, 1:] *= scale[:, None]
    return cs.rec709_oetf(np.clip(cs.oklab_to_linear(lab), 0, 1))


def _regularize_lut(table: np.ndarray, size: int, skin_w: np.ndarray | None = None) -> np.ndarray:
    """H4: Skin-protected steep-cell Laplacian relaxation + neutral-tube per-axis luminance monotonicity.
    Never smudges skin LUT nodes; guarantees zero grey-ramp luminance reversals."""
    t = table.reshape(size, size, size, 3).copy()
    sk_g = (skinmod.smoothstep(0.05, 0.45, skin_w).reshape(size, size, size)
            if skin_w is not None else np.zeros((size, size, size), dtype=np.float64))
    # Enforce per-axis luminance monotonicity inside the neutral tube (all cube corners touching r=g=b)
    b, g, r = np.meshgrid(np.arange(size), np.arange(size), np.arange(size), indexing="ij")
    tube = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) <= 2
    luma_w = np.array([0.2126, 0.7152, 0.0722])
    for _ in range(2):
        for ax in (0, 1, 2):
            ly = t @ luma_w
            ly_mono = np.maximum.accumulate(ly, axis=ax)
            diff = np.where(tube, ly_mono - ly, 0.0)
            if diff.max() > 1e-6:
                t = np.clip(t + diff[..., None], 0.0, 1.0)

    for _ in range(LUT_REG_ITERS):
        node_s = np.zeros((size, size, size), dtype=np.float64)
        for ax in range(3):
            d = np.abs(np.diff(t, axis=ax)) * (size - 1)
            d_max = d.max(axis=-1)
            pad_a, pad_b = [(0, 0)] * 3, [(0, 0)] * 3
            pad_a[ax] = (0, 1)
            pad_b[ax] = (1, 0)
            node_s = np.maximum(node_s, np.maximum(np.pad(d_max, pad_a, mode="edge"),
                                                   np.pad(d_max, pad_b, mode="edge")))
        w = LUT_REG_STRENGTH * skinmod.smoothstep(LUT_REG_SLOPE_THR, LUT_REG_SLOPE_THR + 2.3, node_s) * (1.0 - 0.30 * sk_g)
        if w.max() < 1e-4:
            break
        tp = np.pad(t, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
        nb = (tp[0:-2, 1:-1, 1:-1] + tp[2:, 1:-1, 1:-1]
              + tp[1:-1, 0:-2, 1:-1] + tp[1:-1, 2:, 1:-1]
              + tp[1:-1, 1:-1, 0:-2] + tp[1:-1, 1:-1, 2:]) / 6.0
        t = (1.0 - w[..., None]) * t + w[..., None] * nb
    return t.reshape(-1, 3)


def smooth_skin_weight(model: GradeModel, lab, size):
    """Face-learned skin membership on the LUT grid, blurred.

    The skin cluster is tight (a/b std ~0.013, about one LUT cell), so the raw switch between the
    skin and environment transfers happens inside one cell: v1 had cells up to 16x steep on faces
    and walls (banding). Smoothing on the grid widens only the edge, not the hue range of 'skin'
    (widening the cluster itself in OKLab cost ~1 OKLab-x100 of match accuracy)."""
    raw = model.skin_model.membership(lab).reshape(size, size, size, 1)
    w = _blur3(raw, SKIN_GRID_SIGMA) / _blur3(np.ones_like(raw), SKIN_GRID_SIGMA)
    if w.max() > 1e-6:
        w = w * (raw.max() / w.max())        # the skin core keeps its full weight after the blur
    return np.clip(w.reshape(-1), 0.0, 1.0)


def bake_lut(model: GradeModel, size: int = lutmod.DEFAULT_SIZE) -> np.ndarray:
    g = lutmod.grid(size)
    lab = cs.display709_to_oklab(g)
    skin_w = smooth_skin_weight(model, lab, size) if model.skin_model is not None else None
    table = lutmod.sanitize(_to_display_in_gamut(model.apply(lab, skin_w)))
    if USE_LUT_REG:
        table = lutmod.sanitize(_regularize_lut(table, size, skin_w))
    return table


CST_LUT_SIZE = 65   # log -> display needs the finer grid (33^3 erred up to 0.079 in highlights)


def bake_cst_lut(log_id: str, gamut_id: str, size: int = CST_LUT_SIZE) -> np.ndarray:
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


def compute_prebalance(src_rgb, src_skin_mask, tgt_rgb, protect_skin=False) -> PreBalance:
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
    dev = dev * _highlight_veto(lin_s, lab, dev)
    if protect_skin:
        dev = dev * _skin_veto(lin_s, src_skin_mask.reshape(-1), dev)
    gains = 1.0 + dev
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


def _skin_veto(lin, skin, dev, max_deg=None):
    """Share (0..1) of the WB correction that keeps the subject's skin hue within `max_deg`."""
    if max_deg is None:
        max_deg = SKIN_WB_MAX_DEG
    if skin.sum() < MIN_SAMPLES:
        return 1.0
    ref = lin[skin].mean(axis=0)
    h0 = hue_deg(cs.linear_to_oklab(ref[None]))[0]
    lo, hi = 0.0, 1.0
    if abs((hue_deg(cs.linear_to_oklab((ref * (1.0 + dev))[None]))[0] - h0 + 180) % 360 - 180) <= max_deg:
        return 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        h = hue_deg(cs.linear_to_oklab((ref * (1.0 + mid * dev))[None]))[0]
        if abs((h - h0 + 180) % 360 - 180) <= max_deg:
            lo = mid
        else:
            hi = mid
    return lo


def hue_deg(lab):
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))

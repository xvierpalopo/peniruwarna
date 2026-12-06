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

TONE_WEIGHT = 0.734
BAND_CENTERS = np.array([0.2, 0.5, 0.8])
BAND_WIDTH = 0.158
MIN_SAMPLES = 200
PROTECT_AMOUNT = 0.98
SKIN_GRID_SIGMA = 1.47    # LUT nodes: skin/environment switch spread over several cells (anti-banding)
HIGHLIGHT_NEUTRAL = 0.9       # share of the a/b shift removed from bright, near-neutral colours
WB_MAX_GAIN, WB_MIN_GAIN = 1.33, 0.75
HEADROOM = 0.98               # Pre-Balance may not push the 99.5th percentile above this
MAX_SAMPLES = 80000
# Residual distribution transfer (v2 -> calibrated v3)
OT_SAMPLES = 16000
OT_ITERATIONS = 24
OT_SCALE = np.array([1.0, 2.0, 2.0])     # a/b weigh more in the random projections (hue matters)
OT_AMOUNT = 0.99                         # share of the residual applied where data is dense
OT_L_SHARE = 0.80                        # residual lightness share (balances softer base tone weight)
OT_MAX_AB, OT_MAX_L = 0.103, 0.05        # smooth caps on the residual
OT_NEUTRAL_AB, OT_CHROMA_GAIN = 0.015, 0.776  # a/b residual <= 0.015 + 0.776 x chroma: OT may rotate hue
                                              # families but never paints near-neutrals (pink skies)
GRID_N = 17
GRID_AB = 0.32                           # grid spans a, b in [-0.32, 0.32], L in [0, 1]
GRID_SIGMA = 1.2                         # blur of the displacement field, in grid cells
CONF_K = 4.72                            # samples per (blurred) cell for ~50 % confidence
# Neutral axis (greys / whites follow the reference's own greys per tone band = split toning)
NEUTRAL_C = 0.06                         # "near neutral" chroma in the reference / source statistics
NEUTRAL_W = (0.02, 0.06)                 # input chroma where the neutral rule fades out
NEUTRAL_MIN_SHARE = 0.03                 # band needs this share of near-neutral pixels to trust its tint
NEUTRAL_FALLBACK = 0.3                   # else: this share of the band's mean shift
NEUTRAL_TINT_MAX = (0.040, 0.035, 0.015)  # shadow / mid / highlight caps (clean highlights)
HL_TINT_MAX = 0.015
# Palette Card swatches as key-colour anchors (Opsi 3 -> calibrated v3, radius kept safe for neutrals)
ANCHOR_AMOUNT = 0.58                     # share of the way a footage colour family moves to its swatch
ANCHOR_RADIUS = 0.12                     # a swatch only claims a family already this close (OKLab)
ANCHOR_SIGMA = 0.045                     # reach of each anchor around its family centre
ANCHOR_K = 8
ANCHOR_SOFT = 0.03                       # softmin width when several swatches are near one family
SKIN_WB_MAX_DEG = 3.0                    # Protect skin: Pre-Balance may turn skin hue at most this much
# Selective neutral cast removal + clean highlight roll-off (Fase 1 -> calibrated v3)
NEUTRAL_CAST_MAX_C = 0.09                # detect ambient cast among non-skin pixels below this chroma
NEUTRAL_CAST_SIGMA = 0.045               # chroma weighting when estimating ambient room cast
NEUTRAL_CAST_STRENGTH = 0.825            # share of detected non-skin room cast removed inside LUT
NEUTRAL_CAST_CAP = 0.06                  # max OKLab magnitude of selective neutral cast removal
NEUTRAL_CAST_FADE = (0.045, 0.11)        # input chroma where selective cast removal fades out
HL_CAST_CLEAN = 0.712                    # share of bright non-skin source cast stripped before safe ref tint
HL_SPEC_ROLLOFF = 0.864                  # soft-knee chroma roll-off on NON-SKIN bright pink/magenta glare only
HL_SPEC_CEIL = 0.0155                    # target OKLab chroma ceiling for non-skin bright pink/magenta glare
HL_L_RANGE = (0.68, 0.88)                # lightness ramp for highlight neutrality
HL_C_RANGE = (0.03, 0.08)                # chroma fade-out for highlight neutrality
# Healthy Skin Corridor (OKLab hue deg across Fitzpatrick I..VI: ~38..60 deg)
SKIN_CORRIDOR = (38.0, 60.0)             # healthy skin inside this range stays hue-locked (<= 5 deg)
SKIN_CORRIDOR_CENTER = 46.0              # neutral healthy target centre when recovering cast-damaged skin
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
class Transfer:
    lx: np.ndarray
    ly: np.ndarray
    src_means: np.ndarray   # 3 bands x 2
    tgt_means: np.ndarray
    ab_matrix: np.ndarray   # 2x2
    field: np.ndarray | None = None   # GRID_N^3 x 3 residual displacement (already confidence-weighted)
    neutral_tints: np.ndarray | None = None   # 3 bands x 2: a/b the near-neutral colours move by

    def apply_base(self, lab):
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

    def apply(self, lab):
        lab = np.asarray(lab, dtype=np.float64)
        out = self.apply_base(lab)
        chroma_in = np.hypot(lab[:, 1], lab[:, 2])
        if self.field is not None:
            r = _sample_field(self.field, out)
            r[:, 1:] = _soft_cap(r[:, 1:], OT_NEUTRAL_AB + OT_CHROMA_GAIN * chroma_in[:, None])
            out = out + r
        if self.neutral_tints is not None:
            # Greys keep their own a/b plus the reference's grey tint for their tone band.
            w = (1 - skinmod.smoothstep(NEUTRAL_W[0], NEUTRAL_W[1], chroma_in))[:, None]
            tint = _band_weights(out[:, 0]) @ self.neutral_tints
            out[:, 1:] = (1 - w) * out[:, 1:] + w * (lab[:, 1:] + tint)
        return out

    @staticmethod
    def identity():
        return Transfer(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.zeros((3, 2)), np.zeros((3, 2)), np.eye(2))


# ------------------------------------------------------------------ residual distribution transfer
def _grid_coords(lab):
    g = np.empty_like(lab)
    g[:, 0] = lab[:, 0] * (GRID_N - 1)
    g[:, 1:] = (lab[:, 1:] + GRID_AB) / (2 * GRID_AB) * (GRID_N - 1)
    return np.clip(g, 0, GRID_N - 1)


def _sample_field(field, lab):
    """Trilinear lookup of a GRID_N^3 x C field at OKLab points."""
    g = _grid_coords(lab)
    i0 = np.minimum(np.floor(g).astype(int), GRID_N - 2)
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


def _residual_field(base_out, tgt_lab):
    """Smooth OKLab displacement that carries base_out onto the reference distribution."""
    x = _subsample(base_out, OT_SAMPLES, seed=1)
    t = _subsample(tgt_lab, OT_SAMPLES, seed=2)
    d = _idt(x, t) - x
    d[:, 0] *= OT_L_SHARE
    idx = np.clip(np.round(_grid_coords(x)).astype(int), 0, GRID_N - 1)
    acc = np.zeros((GRID_N, GRID_N, GRID_N, 4))
    np.add.at(acc, (idx[:, 0], idx[:, 1], idx[:, 2]), np.column_stack([d, np.ones(len(d))]))
    acc = _blur3(acc)
    cnt = acc[..., 3:]
    mean_d = acc[..., :3] / np.maximum(cnt, 1e-9)
    conf = cnt / (cnt + CONF_K * len(x) / 16000.0)
    field = mean_d * conf * OT_AMOUNT
    field[..., 1:] = _soft_cap(field[..., 1:], OT_MAX_AB)
    field[..., :1] = OT_MAX_L * np.tanh(field[..., :1] / OT_MAX_L)
    return field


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
    return _limit_code_slope(x, np.maximum.accumulate(y))


CODE_SLOPE = (0.3, 4.0)   # tone-curve slope limits measured on the grey axis in display code values


def _grey_L(code):
    return np.cbrt(cs.rec709_inverse_oetf(code))        # OKLab L of a neutral display value


def _grey_code(L):
    return cs.rec709_oetf(np.clip(L, 0, 1) ** 3)


def _limit_code_slope(x, y):
    """The same L curve, re-limited where the picture lives: display code values.

    Near black a small L lift is a huge code-value stretch (lifted film blacks gave ~9x: noise and
    banding in shadows). Re-sampled densely in code space and slope-clamped there."""
    c = np.linspace(0.0, 1.0, 129)
    lc = _grey_L(c)
    yc = _grey_code(np.interp(lc, x, y))
    dc = np.diff(c)
    for _ in range(6):
        d = np.clip(np.diff(yc), CODE_SLOPE[0] * dc, CODE_SLOPE[1] * dc)
        yc = np.concatenate([[yc[0]], yc[0] + np.cumsum(d)])
    yc = np.maximum.accumulate(np.clip(yc, 0, 1))
    return lc, _grey_L(yc)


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
    tr = Transfer(lx, ly, src_means, tgt_means, T)
    tr.field = _residual_field(tr.apply_base(src_lab), tgt_lab)
    tr.neutral_tints = _neutral_tints(src_lab, tgt_lab, ws, wt, tgt_means - src_means)
    return tr


def _neutral_tints(src_lab, tgt_lab, ws, wt, band_shift):
    """Per tone band: a/b offset from the source's greys to the reference's greys (capped, gated)."""
    ns = np.hypot(src_lab[:, 1], src_lab[:, 2]) < NEUTRAL_C
    nt = np.hypot(tgt_lab[:, 1], tgt_lab[:, 2]) < NEUTRAL_C
    tints = np.zeros((3, 2))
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
        else:
            d = NEUTRAL_FALLBACK * band_shift[k]
            if k == 2:
                d = _gate_highlight_hue(d)
        c = np.hypot(*d)
        tints[k] = d * min(1.0, NEUTRAL_TINT_MAX[k] / c) if c > 1e-9 else 0.0
    return tints


# ------------------------------------------------------------------ skin ops
def _ang_diff(target_deg, src_deg):
    """Signed shortest angle difference (target - src) in [-180, 180)."""
    return (target_deg - src_deg + 180.0) % 360.0 - 180.0


def skin_corridor_shift_deg(src_skin_model: skinmod.SkinModel | None, tgt_lab: np.ndarray,
                            tgt_skin_mask: np.ndarray | None) -> float:
    """Uniform OKLab hue recovery angle (deg) for cast-damaged skin outside the Healthy Skin Corridor.

    - Skin already inside SKIN_CORRIDOR (38..60 deg, covering Fitzpatrick I..VI under normal light):
      returns 0.0 so _protect locks strictly to the subject's natural input hue.
    - Cast-damaged skin outside the corridor (e.g. clip4 at ~14 deg magenta or green neon cast):
      computes a smooth rotation back into the healthy corridor (~43..54 deg, harmonised with the
      reference mood/skin) so shadows, midtones and forehead highlights recover uniformly.
    """
    if src_skin_model is None:
        return 0.0
    h_src = float(src_skin_model.hue_deg)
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
    h_mood = float(np.clip(SKIN_CORRIDOR_CENTER + 75.0 * b_mid, 43.0, 54.0))
    h_target = h_mood
    if tgt_skin_mask is not None and tgt_skin_mask.sum() >= MIN_SAMPLES:
        tm_mean = tgt_lab[tgt_skin_mask].mean(axis=0)
        h_ref = float(np.degrees(np.arctan2(tm_mean[2], tm_mean[1])))
        if lo <= h_ref <= hi:
            h_target = 0.5 * h_mood + 0.5 * float(np.clip(h_ref, 43.0, 54.0))

    delta = ramp * _ang_diff(h_target, h_src)
    return float(np.clip(delta, -SKIN_RECOVERY_MAX_DEG, SKIN_RECOVERY_MAX_DEG))


def _skin_recovery_weight(lab, src_hue_deg: float):
    """Smooth Gaussian hue & chroma weight spanning shadow..highlight skin, zero on neutral/other-hue walls."""
    c = np.hypot(lab[:, 1], lab[:, 2])
    h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    dh = _ang_diff(h, src_hue_deg)
    w_hue = np.exp(-0.5 * (dh / SKIN_RECOVERY_HUE_SIGMA) ** 2)
    w_c = skinmod.smoothstep(0.010, 0.026, c) * (1.0 - skinmod.smoothstep(0.14, 0.22, c))
    w_l = skinmod.smoothstep(0.14, 0.28, lab[:, 0]) * (1.0 - skinmod.smoothstep(0.92, 0.98, lab[:, 0]))
    return w_hue * w_c * w_l


def _protect(lab_in, lab_out, hue_shift_deg: float = 0.0):
    """Keep the input hue (+ optional healthy-corridor recovery shift), limit chroma change, keep matched L."""
    out = lab_out.copy()
    c_in = np.hypot(lab_in[:, 1], lab_in[:, 2])
    c_out = np.hypot(lab_out[:, 1], lab_out[:, 2])
    c = np.clip(c_out, 0.85 * c_in, 1.15 * c_in)
    h = np.arctan2(lab_in[:, 2], lab_in[:, 1]) + np.radians(hue_shift_deg)
    out[:, 1], out[:, 2] = c * np.cos(h), c * np.sin(h)
    return out


def _hue_keep_transfer(env: Transfer) -> Transfer:
    """Tone from the environment match, colour untouched (skin target missing)."""
    return Transfer(env.lx, env.ly, np.zeros((3, 2)), np.zeros((3, 2)), np.eye(2))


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

    def apply(self, lab, skin_w=None):
        """skin_w: optional precomputed skin membership (bake_lut passes a grid-smoothed one)."""
        lab = np.asarray(lab, dtype=np.float64)
        if self.skin_model is not None and skin_w is None:
            skin_w = self.skin_model.membership(lab)
        skin_guard = skinmod.smoothstep(0.05, 0.55, skin_w) if self.skin_model is not None else np.zeros(len(lab))
        rec_w = (_skin_recovery_weight(lab, self.skin_model.hue_deg)
                 if (self.skin_model is not None and abs(self.skin_recovery_deg) > 0.1)
                 else np.zeros(len(lab)))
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
            # Cast-damaged skin (skin_recovery_deg != 0): uniform smooth hue recovery across
            # shadows, midtones and forehead specular highlights without chroma desaturation.
            w_base = skinmod.smoothstep(0.05, 0.55, skin_w)
            w_eff = np.maximum(w_base, rec_w) if abs(self.skin_recovery_deg) > 0.1 else w_base
            w = PROTECT_AMOUNT * w_eff[:, None]
            out = (1 - w) * out + w * _protect(lab, out, hue_shift_deg=self.skin_recovery_deg)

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
    # Soft assignment: a family between two swatches heads for their weighted middle instead of
    # snapping to one (which would pull it away from the other key colour).
    dist = np.linalg.norm(centres[:, None, :] - sw[None], axis=-1)              # K x S
    w = np.exp(-0.5 * (dist / ANCHOR_SOFT) ** 2) * (dist < ANCHOR_RADIUS)
    keep = w.sum(axis=1) > 1e-6
    if not keep.any():
        return None
    target = (w[keep] @ sw) / w[keep].sum(axis=1, keepdims=True)
    deltas = (target - centres[keep]) * ANCHOR_AMOUNT
    deltas[:, 0] *= 0.5                                  # key colours steer hue/chroma more than tone
    return centres[keep], deltas


def build_model(src_rgb, src_skin_mask, src_skin_model, tgt_rgb, tgt_skin_mask, separate, protect, swatches=None):
    """src_rgb: HxWx3 display (pre-balanced). tgt_rgb: Nx3 or HxWx3 display. masks: same leading shape.
    swatches: optional Palette Card key colours (display RGB) used as anchors."""
    s = cs.display709_to_oklab(src_rgb.reshape(-1, 3))
    t = cs.display709_to_oklab(tgt_rgb.reshape(-1, 3))
    sm = src_skin_mask.reshape(-1)
    tm = tgt_skin_mask.reshape(-1) if tgt_skin_mask is not None else np.zeros(len(t), bool)
    neutral_cast = estimate_neutral_cast(s, sm)
    s_guard = (skinmod.smoothstep(0.05, 0.55, src_skin_model.membership(s))
               if src_skin_model is not None else np.zeros(len(s)))
    s_clean = _remove_neutral_cast(s, s_guard, neutral_cast)
    t_all = t_env = t_skin = None
    if separate and src_skin_model is not None:
        enough_env = (~sm).sum() >= MIN_SAMPLES and (~tm).sum() >= MIN_SAMPLES
        # t_all is unused when the environment gets its own transfer: skip its fit (~0.25 s).
        t_env = fit_transfer(_subsample(s_clean[~sm]), _subsample(t[~tm])) if enough_env else None
        if t_env is None:
            t_all = t_env = fit_transfer(_subsample(s_clean), _subsample(t))
        if tm.sum() >= MIN_SAMPLES and sm.sum() >= MIN_SAMPLES:
            t_skin = fit_transfer(_subsample(s[sm]), _subsample(t[tm]))
        else:
            t_skin = _hue_keep_transfer(t_env)
    else:
        t_all = fit_transfer(_subsample(s_clean), _subsample(t))
    spec_l0 = float(min(HL_L_RANGE[0], max(0.54, np.percentile(s[:, 0], 95) - 0.05)))
    rec_deg = skin_corridor_shift_deg(src_skin_model, t, tm if tm.any() else None) if protect else 0.0
    gm = GradeModel(t_all, t_env, t_skin, src_skin_model, separate, protect,
                    highlight_tint(s_clean, t), neutral_cast=neutral_cast, spec_l0=spec_l0,
                    skin_recovery_deg=rec_deg)
    if swatches:
        gm.anchors = _swatch_anchors(gm.apply(_subsample(s, 20000, seed=4)), swatches)
    return gm


# ------------------------------------------------------------------ LUT bake
GAMUT_SOFT = 0.731    # relative chroma (1 = Rec.709 boundary) where soft compression starts
GAMUT_KMAX = 4.0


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
    """OKLab -> Rec.709 display with SOFT chroma compression at constant L and hue.

    Relative chroma r = 1 / boundary scale. Up to GAMUT_SOFT nothing changes; above it r rolls off
    smoothly toward the boundary, so saturated colours keep their order and the LUT has no corner
    (v1 clipped chroma exactly at the boundary: node-to-node slopes up to 16x = banding risk)."""
    lab = np.asarray(lab, dtype=np.float64).copy()
    lab[:, 0] = np.clip(lab[:, 0], 0.0, 1.0)
    kb = _boundary_scale(lab)
    r = 1.0 / np.maximum(kb, 1e-9)              # no chroma possible (L at 0 or 1): r huge -> scale ~0
    span = 1.0 - GAMUT_SOFT
    u = np.maximum(r - GAMUT_SOFT, 0.0)
    r2 = np.where(r > GAMUT_SOFT, GAMUT_SOFT + span * u / (u + span), r)
    scale = np.where(r > 1e-12, r2 / np.maximum(r, 1e-12), 1.0)
    lab[:, 1:] *= scale[:, None]
    return cs.rec709_oetf(np.clip(cs.oklab_to_linear(lab), 0, 1))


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
    return lutmod.sanitize(_to_display_in_gamut(model.apply(lab, skin_w)))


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

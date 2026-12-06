"""Smart Reference Parser: film_still | palette_card | swatch_only.

Palette Card = film frame on top, white separator, strip of colour blocks below.
White borders/separators are trimmed so they never pollute highlights or the
tonal distribution of the target.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import colorspace as cs
from .errors import EngineError

KINDS = ("film_still", "palette_card", "swatch_only")
SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".webp")
MAX_SAMPLES = 60000
SWATCH_SHARE_IN_CARD = 0.25  # palette strip share of the target distribution


@dataclass
class Swatch:
    rgb: tuple
    weight: float
    rect: tuple

    @property
    def hex(self):
        return "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in self.rgb)

    def to_dict(self):
        lab = cs.display709_to_oklab(np.array(self.rgb)[None])[0]
        return {"rgb": [round(c, 5) for c in self.rgb], "hex": self.hex,
                "oklab": [round(float(v), 5) for v in lab], "weight": round(self.weight, 5)}


@dataclass
class ReferenceAnalysis:
    path: str
    image: np.ndarray            # HxWx3 float 0..1 (display encoded)
    kind: str                    # kind actually used
    detected_kind: str
    confidence: float
    scene_rect: tuple | None     # (x, y, w, h)
    strip_rect: tuple | None
    swatches: list = field(default_factory=list)

    def scene_pixels_2d(self):
        if self.scene_rect is None:
            return None
        x, y, w, h = self.scene_rect
        return self.image[y:y + h, x:x + w]

    def target(self, scene_mask=None, rng_seed=0):
        """(Nx3 display samples, N bool skin flags) describing the look to match.

        scene_mask: optional HxW bool over the scene crop (reference skin)."""
        rng = np.random.default_rng(rng_seed)
        parts, flags = [], []
        if self.kind != "swatch_only":
            scene = self.scene_pixels_2d().reshape(-1, 3)
            m = np.zeros(len(scene), bool) if scene_mask is None else scene_mask.reshape(-1)
            pick = rng.choice(len(scene), min(len(scene), MAX_SAMPLES), replace=False)
            parts.append(scene[pick])
            flags.append(m[pick])
        if self.swatches and self.kind != "film_still":
            share = 1.0 if self.kind == "swatch_only" else SWATCH_SHARE_IN_CARD
            total = MAX_SAMPLES if not parts else int(len(parts[0]) * share / (1 - share))
            for s in self.swatches:
                k = max(1, int(round(total * s.weight)))
                # Small jitter so a flat swatch acts as a narrow cluster, not a spike.
                parts.append(np.clip(np.array(s.rgb) + rng.normal(0, 0.01, (k, 3)), 0, 1))
                flags.append(np.zeros(k, bool))
        return np.concatenate(parts, axis=0), np.concatenate(flags)

    def target_samples(self, rng_seed=0) -> np.ndarray:
        return self.target(rng_seed=rng_seed)[0]

    def to_dict(self):
        h, w = self.image.shape[:2]
        return {
            "path": self.path, "kind": self.kind, "detectedKind": self.detected_kind,
            "confidence": round(self.confidence, 3), "size": [w, h],
            "sceneRect": _rect_dict(self.scene_rect), "stripRect": _rect_dict(self.strip_rect),
            "swatches": [s.to_dict() for s in self.swatches],
        }


def _rect_dict(r):
    return None if r is None else {"x": int(r[0]), "y": int(r[1]), "w": int(r[2]), "h": int(r[3])}


# ---------------------------------------------------------------- loading
def load_rgb(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise EngineError("FILE_NOT_FOUND", "Reference not found: " + path)
    if not path.lower().endswith(SUPPORTED_EXT):
        raise EngineError("UNSUPPORTED_IMAGE", "Use JPEG, PNG or WEBP: " + path)
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise EngineError("UNSUPPORTED_IMAGE", "Cannot decode image: " + path)
    return bgr[..., ::-1].astype(np.float64) / 255.0


def white_mask(rgb: np.ndarray) -> np.ndarray:
    return (rgb.min(axis=-1) > 0.86) & (np.ptp(rgb, axis=-1) < 0.10)


# ---------------------------------------------------------------- 1-D helpers
def _runs(mask: np.ndarray):
    """[start, end) runs of True."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _trim_white(region_white: np.ndarray, axis: int, thresh=0.85):
    """Indices [a, b) of lines along `axis` that are not mostly white."""
    frac = region_white.mean(axis=axis)
    keep = np.flatnonzero(frac < thresh)
    if len(keep) == 0:
        return 0, 0
    return int(keep[0]), int(keep[-1]) + 1


def _split_blocks(img: np.ndarray, x0, y0, x1, y1, axis: int):
    """Split a strip into colour blocks along `axis` (1 = columns -> horizontal strip).

    Boundaries are white gap lines or sharp colour jumps. Returns list of rects.
    """
    region = img[y0:y1, x0:x1]
    white = white_mask(region)
    n = region.shape[axis]
    other = region.shape[1 - axis]
    a, b = int(other * 0.2), max(int(other * 0.8), int(other * 0.2) + 1)
    inner = region[a:b] if axis == 1 else region[:, a:b]
    prof = np.median(inner, axis=0 if axis == 1 else 1)          # n x 3
    gap = white.mean(axis=0 if axis == 1 else 1) > 0.6
    jump = np.zeros(n, bool)
    jump[1:] = np.linalg.norm(np.diff(prof, axis=0), axis=1) > 0.06
    content = ~gap
    min_len = max(3, int(0.02 * n))
    rects = []
    for s, e in _runs(content):
        cuts = [s] + [i for i in np.flatnonzero(jump[s + 1:e]) + s + 1] + [e]
        for cs_, ce in zip(cuts[:-1], cuts[1:]):
            if ce - cs_ >= min_len:
                rects.append((x0 + cs_, y0, ce - cs_, y1 - y0) if axis == 1 else (x0, y0 + cs_, x1 - x0, ce - cs_))
    return _merge_similar(img, rects, axis)


def _merge_similar(img, rects, axis):
    """Merge neighbours whose colours match (a JPEG ramp inside one block)."""
    out = []
    for r in rects:
        if out and np.linalg.norm(_block_color(img, out[-1]) - _block_color(img, r)) < 0.035:
            p = out[-1]
            out[-1] = (p[0], p[1], r[0] + r[2] - p[0], p[3]) if axis == 1 else (p[0], p[1], p[2], r[1] + r[3] - p[1])
        else:
            out.append(r)
    return out


def _inset(r, frac=0.2):
    x, y, w, h = r
    dx, dy = int(w * frac), int(h * frac)
    return x + dx, y + dy, max(1, w - 2 * dx), max(1, h - 2 * dy)


def _block_color(img, r):
    x, y, w, h = _inset(r)
    return np.median(img[y:y + h, x:x + w].reshape(-1, 3), axis=0)


def _block_flat(img, r):
    x, y, w, h = _inset(r)
    return float(img[y:y + h, x:x + w].reshape(-1, 3).std(axis=0).max())


def _blocks_valid(img, rects, min_blocks=3, max_blocks=24):
    if not (min_blocks <= len(rects) <= max_blocks):
        return 0.0
    flat = np.array([_block_flat(img, r) for r in rects])
    if np.mean(flat < 0.06) < 0.9:
        return 0.0
    sizes = np.array([r[2] * r[3] for r in rects], float)
    cv = sizes.std() / sizes.mean()
    if cv > 0.6:
        return 0.0
    return float(np.clip(1.0 - cv - flat.mean() * 4, 0.3, 1.0))


def _swatches(img, rects):
    sizes = np.array([r[2] * r[3] for r in rects], float)
    return [Swatch(tuple(float(c) for c in _block_color(img, r)), float(s / sizes.sum()), tuple(int(v) for v in r))
            for r, s in zip(rects, sizes)]


# ---------------------------------------------------------------- detectors
def _detect_palette_card(img):
    H, W = img.shape[:2]
    white = white_mask(img)
    row_content = white.mean(axis=1) < 0.85
    bands = [(s, e) for s, e in _runs(row_content) if e - s >= max(3, 0.03 * H)]
    if len(bands) < 2:
        return None
    scene = max(bands, key=lambda b: b[1] - b[0])
    below = [b for b in bands if b[0] >= scene[1]]
    if not below:
        return None
    strip = below[-1]
    sh = strip[1] - strip[0]
    if not (0.06 * H <= sh <= 0.40 * H) or (scene[1] - scene[0]) < 0.45 * H:
        return None
    margin = max(1, int(round(0.006 * H)))
    # Strip: trim white columns, split into blocks.
    sx0, sx1 = _trim_white(white[strip[0]:strip[1]], axis=0)
    rects = _split_blocks(img, sx0, strip[0], sx1, strip[1], axis=1)
    score = _blocks_valid(img, rects)
    if score == 0.0:
        return None
    # Scene: trim white border columns and JPEG halo rows/cols.
    y0, y1 = scene[0] + margin, scene[1] - margin
    cx0, cx1 = _trim_white(white[y0:y1], axis=0)
    x0, x1 = cx0 + margin, cx1 - margin
    scene_rect = (x0, y0, x1 - x0, y1 - y0)
    strip_rect = (sx0, strip[0], sx1 - sx0, sh)
    return scene_rect, strip_rect, _swatches(img, rects), 0.6 + 0.4 * score


def _detect_swatch_only(img):
    H, W = img.shape[:2]
    white = white_mask(img)
    x0, x1 = _trim_white(white, axis=0)
    y0, y1 = _trim_white(white, axis=1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    best = None
    for axis in (1, 0):
        rects = _split_blocks(img, x0, y0, x1, y1, axis)
        # Grid layout: split each band along the other axis too.
        grid = []
        for r in rects:
            sub = _split_blocks(img, r[0], r[1], r[0] + r[2], r[1] + r[3], 1 - axis)
            grid.extend(sub if len(sub) > 1 else [r])
        for cand in (rects, grid):
            score = _blocks_valid(img, cand, min_blocks=2, max_blocks=64)
            covered = sum(r[2] * r[3] for r in cand) / float((x1 - x0) * (y1 - y0))
            if score and covered > 0.75 and (best is None or score > best[1]):
                best = (cand, score)
    if best is None:
        return None
    return _swatches(img, best[0]), 0.6 + 0.4 * best[1]


def analyze(path: str, kind: str = "auto") -> ReferenceAnalysis:
    if kind not in ("auto",) + KINDS:
        raise EngineError("BAD_REQUEST", "reference.kind must be auto|" + "|".join(KINDS))
    img = load_rgb(path)
    H, W = img.shape[:2]
    full = (0, 0, W, H)
    card = _detect_palette_card(img)
    swo = None if card else _detect_swatch_only(img)
    if card:
        detected, conf = "palette_card", card[3]
    elif swo:
        detected, conf = "swatch_only", swo[1]
    else:
        detected, conf = "film_still", 0.7
    use = detected if kind == "auto" else kind

    if use == "palette_card":
        card = card or _detect_palette_card(img)
        if card is None:  # forced but not found: whole image as scene, no swatches
            return ReferenceAnalysis(path, img, use, detected, 0.0, full, None, [])
        return ReferenceAnalysis(path, img, use, detected, conf if detected == use else 0.5,
                                 card[0], card[1], card[2])
    if use == "swatch_only":
        swo = swo or _detect_swatch_only(img)
        if swo is None:
            raise EngineError("UNSUPPORTED_IMAGE", "No colour blocks found in swatch image",
                              "Pick 'Film Still' or 'Auto' for this reference")
        return ReferenceAnalysis(path, img, use, detected, swo[1], None, None, swo[0])
    return ReferenceAnalysis(path, img, "film_still", detected, conf if detected == use else 0.5, full, None, [])

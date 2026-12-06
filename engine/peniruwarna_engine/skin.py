"""Face-anchored skin model (multi-tone) in OKLab.

1. YuNet finds faces (offline ONNX via OpenCV).
2. Skin colour is learned ONLY from the inner face area of each face, through a
   broad, tone-agnostic skin gate (hue/chroma/lightness ranges that cover light,
   tan and dark skin), then a robust mean/covariance.
3. The spatial skin mask = colour membership AND near a person (face box grown
   to neck/shoulders). Skin-coloured surroundings (wood, sand, walls) far from
   any face are counted as environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import colorspace as cs

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet_2023mar.onnx")
DETECT_MAX_SIDE = 1280
SCORE_THRESHOLD = 0.6
MIN_FACE_FRAC = 0.02          # ignore faces smaller than 2% of the short side
USE_MULTI_SKIN = True         # H3: per-face Mixture-of-Gaussians for multi-race scenes


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float

    def to_dict(self, W, H):
        return {"x": round(self.x / W, 4), "y": round(self.y / H, 4), "w": round(self.w / W, 4),
                "h": round(self.h / H, 4), "score": round(self.score, 3)}


@dataclass
class SkinModel:
    mean: np.ndarray            # OKLab (3,)
    cov: np.ndarray             # 3x3
    faces: list = field(default_factory=list)
    clusters: list = field(default_factory=list)  # list of (mean_i, cov_i) for multi-race frames

    def membership(self, lab: np.ndarray) -> np.ndarray:
        """0..1 likelihood that an OKLab colour is this person's skin."""
        pts = lab.reshape(-1, 3)
        if self.clusters:
            ms = []
            for m, c in self.clusters:
                d = pts - m
                m2 = np.einsum("ni,ij,nj->n", d, np.linalg.inv(c), d)
                dist = np.sqrt(np.maximum(m2, 0))
                ms.append(1.0 - smoothstep(2.0, 4.0, dist))
            return np.maximum.reduce(ms).reshape(lab.shape[:-1])
        d = pts - self.mean
        m2 = np.einsum("ni,ij,nj->n", d, np.linalg.inv(self.cov), d)
        dist = np.sqrt(np.maximum(m2, 0))
        return (1.0 - smoothstep(2.0, 4.0, dist)).reshape(lab.shape[:-1])

    @property
    def hue_deg(self):
        return float(np.degrees(np.arctan2(self.mean[2], self.mean[1])))


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def skin_gate(lab: np.ndarray) -> np.ndarray:
    """Broad, tone-agnostic skin locus in OKLab (light .. very dark skin, tinted light).

    Used only to pick face seed pixels; membership itself is face-learned."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(b, a))
    chroma = np.hypot(a, b)
    g_h = smoothstep(-15, 8, hue) * (1 - smoothstep(100, 120, hue))
    g_c = smoothstep(0.004, 0.012, chroma) * (1 - smoothstep(0.20, 0.26, chroma))
    g_l = smoothstep(0.10, 0.18, L) * (1 - smoothstep(0.93, 0.98, L))
    return g_h * g_c * g_l


_detector = None


def detect_faces(rgb: np.ndarray) -> list[Face]:
    global _detector
    H, W = rgb.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(H, W))
    small = cv2.resize(rgb, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    bgr = (np.clip(small[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w = bgr.shape[:2]
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(os.path.realpath(MODEL_PATH), "", (w, h), SCORE_THRESHOLD, 0.3, 50)
    _detector.setInputSize((w, h))
    _, found = _detector.detect(bgr)
    faces = []
    min_side = MIN_FACE_FRAC * min(H, W)
    for f in ([] if found is None else found):
        x, y, fw, fh = (float(v) / scale for v in f[:4])
        if min(fw, fh) >= min_side:
            faces.append(Face(x, y, fw, fh, float(f[-1])))
    return faces


def _face_seed(lab_img: np.ndarray, face: Face) -> np.ndarray:
    """Inner cheeks/nose/mouth area: avoids hair, background and most of the eyes."""
    H, W = lab_img.shape[:2]
    x0, x1 = int(face.x + 0.2 * face.w), int(face.x + 0.8 * face.w)
    y0, y1 = int(face.y + 0.3 * face.h), int(face.y + 0.9 * face.h)
    x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
    return lab_img[y0:y1, x0:x1].reshape(-1, 3)


def _robust_stats(samples: np.ndarray, cov_scale: float = 1.5):
    keep = samples
    for _ in range(3):
        med = np.median(keep, axis=0)
        mad = np.median(np.abs(keep - med), axis=0) * 1.4826 + 1e-4
        ok = np.all(np.abs(samples - med) <= 2.5 * mad, axis=1)
        if ok.sum() < 30:
            break
        keep = samples[ok]
    mean = keep.mean(axis=0)
    cov = np.cov(keep.T) * cov_scale ** 2
    floor = np.diag([0.03, 0.010, 0.012]) ** 2
    cov = cov + floor
    return mean, cov


def build_model(rgb: np.ndarray, faces: list[Face] | None = None) -> SkinModel | None:
    """rgb: display-encoded Rec.709 0..1. Returns None when no usable face."""
    faces = detect_faces(rgb) if faces is None else faces
    if not faces:
        return None
    lab = cs.display709_to_oklab(rgb)
    seeds = []
    for f in faces:
        s = _face_seed(lab, f)
        s = s[skin_gate(s) > 0.3]
        if len(s) >= 30:
            seeds.append(s)
    if not seeds:
        return None
    mean, cov = _robust_stats(np.concatenate(seeds))
    clusters = []
    if USE_MULTI_SKIN and len(seeds) >= 2:
        groups: list[list[np.ndarray]] = []
        g_means: list[np.ndarray] = []
        for s in seeds:
            if len(s) < 80:
                continue
            m_i, _ = _robust_stats(s)
            merged = False
            for idx, gm in enumerate(g_means):
                if abs(m_i[0] - gm[0]) < 0.14 and np.hypot(m_i[1] - gm[1], m_i[2] - gm[2]) < 0.030:
                    groups[idx].append(s)
                    g_means[idx], _ = _robust_stats(np.concatenate(groups[idx]))
                    merged = True
                    break
            if not merged:
                groups.append([s])
                g_means.append(m_i)
        if len(groups) >= 2:
            clusters = [_robust_stats(np.concatenate(g), cov_scale=1.15) for g in groups]
    return SkinModel(mean, cov, faces, clusters)


def person_region(shape, faces: list[Face]) -> np.ndarray:
    """Face boxes grown to cover forehead, ears, neck, shoulders and arms nearby."""
    H, W = shape[:2]
    m = np.zeros((H, W), bool)
    for f in faces:
        x0, x1 = int(f.x - 1.2 * f.w), int(f.x + 2.2 * f.w)
        y0, y1 = int(f.y - 0.4 * f.h), int(f.y + 4.0 * f.h)
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return m


def skin_mask(rgb: np.ndarray, model: SkinModel | None) -> np.ndarray:
    """HxW bool: skin pixels belonging to detected people."""
    if model is None:
        return np.zeros(rgb.shape[:2], bool)
    lab = cs.display709_to_oklab(rgb)
    return (model.membership(lab) > 0.5) & person_region(rgb.shape, model.faces)

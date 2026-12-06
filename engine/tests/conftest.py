import os
import pathlib

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
PALETTE_DIR = REPO / "Film Color Palette"  # READ-ONLY fixture folder
CLIP_DIR = REPO / "Clip Film"              # READ-ONLY, gitignored
SLOG_DIR = REPO / "REAL SLOG"              # READ-ONLY, gitignored (Sony S-Log3 sample)

PALETTE_CARDS = ["images.jpeg", "images (1).jpeg", "images (2).jpeg", "images (3).jpeg"]
FILM_STILLS = ["images (4).jpeg", "images (5).jpeg", "images (6).jpeg"]


def fixture(name: str) -> str:
    p = PALETTE_DIR / name
    if not p.exists():
        pytest.skip("fixture missing: " + str(p))
    return str(p)


@pytest.fixture
def tmp_out(tmp_path):
    return tmp_path


@pytest.fixture(autouse=True)
def _readonly_guard():
    """Fail any test that touches the read-only fixture folders."""
    def snap():
        out = {}
        for d in (PALETTE_DIR, CLIP_DIR, SLOG_DIR):
            if d.exists():
                for p in d.iterdir():
                    if p.suffix in (".crdownload", ".part", ".download"):
                        continue  # browser still writing it; not ours
                    st = p.stat()
                    out[str(p)] = (st.st_size, st.st_mtime_ns)
        return out
    before = snap()
    yield
    assert snap() == before, "read-only fixture folder was modified"


def save_png(path, rgb01: np.ndarray) -> str:
    import cv2
    bgr = (np.clip(rgb01, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), bgr)
    return str(path)


os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

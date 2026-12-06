"""3D LUT grid, Adobe-compatible .cube writer/reader and trilinear apply."""
from __future__ import annotations

import os

import numpy as np

DEFAULT_SIZE = 33


def grid(n: int = DEFAULT_SIZE) -> np.ndarray:
    """(n^3, 3) input RGB in .cube order: red changes fastest, then green, then blue."""
    v = np.linspace(0.0, 1.0, n)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1)


def sanitize(table: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(table, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def stats(table: np.ndarray) -> dict:
    return {"min": float(table.min()), "max": float(table.max()),
            "nanCount": int(np.isnan(table).sum()),
            "clippedFraction": float(np.mean((table <= 0.0) | (table >= 1.0)))}


def write_cube(path: str, table: np.ndarray, title: str = "peniruwarna") -> None:
    n = round(len(table) ** (1 / 3))
    assert n ** 3 == len(table), "table must be n^3 x 3"
    table = sanitize(table)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    safe_title = title.replace('"', "'")[:120]
    lines = ['TITLE "%s"' % safe_title, "LUT_3D_SIZE %d" % n,
             "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    lines += ["%.6f %.6f %.6f" % tuple(row) for row in table]
    tmp = path + ".part"
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def read_cube(path: str) -> np.ndarray:
    n, rows = None, []
    with open(path, encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("LUT_3D_SIZE"):
                n = int(line.split()[1])
            elif line[0].isdigit() or line[0] in "-.":
                rows.append([float(v) for v in line.split()])
    t = np.array(rows)
    assert n and t.shape == (n ** 3, 3), "bad cube"
    return t


def apply(table: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Trilinear lookup of display RGB (..., 3) through a cube table."""
    n = round(len(table) ** (1 / 3))
    lut = table.reshape(n, n, n, 3)  # [b, g, r]
    p = np.clip(rgb, 0, 1).reshape(-1, 3) * (n - 1)
    i0 = np.clip(np.floor(p).astype(int), 0, n - 2)
    f = p - i0
    out = np.zeros_like(p)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = ((f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1])
                     * (f[:, 2] if db else 1 - f[:, 2]))
                out += w[:, None] * lut[i0[:, 2] + db, i0[:, 1] + dg, i0[:, 0] + dr]
    return out.reshape(rgb.shape)

"""Build After Effects animation presets (.ffx) that carry an Apply Color LUT.

Why: AE scripting cannot set the LUT of `Apply Color LUT` (adding the effect
always opens a file dialog). AE stores the loaded LUT as an ICC v4 DeviceLink
profile inside the effect's `sdat` chunk, so we take a preset AE itself saved
(templates/apply_color_lut_33.ffx), swap the 33^3 CLUT, fix the ICC profile ID
and the display name, and re-serialize the RIFX tree. JSX then calls
layer.applyPreset(File). Verified pixel-exact in AE 25.3.
"""
from __future__ import annotations

import hashlib
import os
import struct

import numpy as np

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "..", "templates", "apply_color_lut_33.ffx")
N = 33                 # grid of the template; presets may carry any n^3 (33 match, 65 CST)
SDAT_ICC_OFFSET = 28
SDAT_ICC_SIZE = 16     # sdat header bytes 16..19 repeat the ICC profile size
DESC_CHARS = 33  # fixed-width slot in the template's ICC 'desc' (keeps ICC layout unchanged)


# ----------------------------------------------------------------- RIFX tree
def parse(raw: bytes):
    """-> ['RIFX', form_type, children, trailer]; child = (id, bytes) or ['LIST', type, children].

    trailer = bytes after the RIFX chunk (AE appends an XMP packet); kept verbatim."""
    assert raw[:4] == b"RIFX", "not a RIFX file"
    size = struct.unpack(">I", raw[4:8])[0]
    return ["RIFX", raw[8:12], _parse_children(raw, 12, 8 + size), raw[8 + size:]]


def _parse_children(raw, off, end):
    out = []
    while off + 8 <= end:
        cid, size = raw[off:off + 4], struct.unpack(">I", raw[off + 4:off + 8])[0]
        body = off + 8
        if cid == b"LIST":
            out.append(["LIST", raw[body:body + 4], _parse_children(raw, body + 4, body + size)])
        else:
            out.append((cid, raw[body:body + size]))
        off = body + size + (size & 1)
    return out


def _ser_children(children) -> bytes:
    parts = []
    for c in children:
        if isinstance(c, list):
            payload = c[1] + _ser_children(c[2])
            parts.append(b"LIST" + struct.pack(">I", len(payload)) + payload)
        else:
            cid, data = c
            parts.append(cid + struct.pack(">I", len(data)) + data)
        if len(parts[-1]) & 1:
            parts.append(b"\0")
    return b"".join(parts)


def serialize(tree) -> bytes:
    payload = tree[1] + _ser_children(tree[2])
    return b"RIFX" + struct.pack(">I", len(payload)) + payload + tree[3]


def _walk(children):
    for c in children:
        yield c
        if isinstance(c, list):
            yield from _walk(c[2])


# ----------------------------------------------------------------- ICC helpers
def _icc_tags(icc: bytes):
    n = struct.unpack(">I", icc[128:132])[0]
    return {bytes(icc[132 + 12 * i:136 + 12 * i]): struct.unpack(">II", icc[136 + 12 * i:144 + 12 * i]) for i in range(n)}


def _clut_offset(icc: bytes) -> tuple[int, int]:
    """-> (offset of CLUT samples, grid size)."""
    t = _icc_tags(icc)[b"A2B0"][0]
    assert icc[t:t + 4] == b"mAB ", "unexpected A2B0 type"
    off_clut = struct.unpack(">I", icc[t + 24:t + 28])[0]
    c = t + off_clut
    n = icc[c]
    assert list(icc[c:c + 3]) == [n, n, n] and icc[c + 16] == 2, "expected an n^3 16-bit CLUT"
    return c + 20, n


def _resize_clut(icc: bytearray, n: int) -> bytearray:
    """Return a copy of the template ICC whose A2B0 CLUT has n^3 grid points (A2B0 is the last tag,
    the CLUT is followed only by the A curves): grow the CLUT, shift the A-curve offset, fix sizes."""
    tags = _icc_tags(icc)
    t, tsize = tags[b"A2B0"]
    assert t + tsize == len(icc) and max(o + s for o, s in tags.values()) == len(icc), "A2B0 must be last"
    c, old = _clut_offset(icc)
    if n == old:
        return icc
    a_off = struct.unpack(">I", icc[t + 28:t + 32])[0]
    assert t + a_off == c + old ** 3 * 6 + ((-(old ** 3 * 6)) % 4), "unexpected mAB layout"
    tail = icc[t + a_off:]
    data = n ** 3 * 6
    pad = (-data) % 4
    out = bytearray(icc[:c]) + bytearray(data + pad) + tail
    out[c - 20:c - 17] = bytes([n, n, n])
    struct.pack_into(">I", out, t + 28, (c - t) + data + pad)                  # A curves offset
    count = struct.unpack(">I", out[128:132])[0]
    for i in range(count):                                                     # A2B0 tag size
        if bytes(out[132 + 12 * i:136 + 12 * i]) == b"A2B0":
            struct.pack_into(">I", out, 140 + 12 * i, len(out) - t)
    struct.pack_into(">I", out, 0, len(out))                                   # profile size
    return out


def _fix_profile_id(icc: bytearray):
    p = bytearray(icc)
    p[44:48] = p[64:68] = b"\0" * 4
    p[84:100] = b"\0" * 16
    icc[84:100] = hashlib.md5(p).digest()


def _set_desc(icc: bytearray, text: str):
    off, _ = _icc_tags(icc)[b"desc"]
    length, start = struct.unpack(">II", icc[off + 20:off + 28])
    assert length == (DESC_CHARS + 1) * 2
    s = (text[:DESC_CHARS].ljust(DESC_CHARS) + "\0").encode("utf-16-be")
    icc[off + start:off + start + len(s)] = s


def _sdat(tree):
    for c in _walk(tree[2]):
        if isinstance(c, tuple) and c[0] == b"sdat":
            return c
    raise ValueError("template has no sdat chunk")


def extract_icc(blob: bytes) -> bytes:
    data = _sdat(parse(blob))[1]
    size = struct.unpack(">I", data[SDAT_ICC_OFFSET:SDAT_ICC_OFFSET + 4])[0]
    return data[SDAT_ICC_OFFSET:SDAT_ICC_OFFSET + size]


def read_clut(blob: bytes) -> np.ndarray:
    """Back to .cube order (red fastest)."""
    icc = extract_icc(blob)
    c, n = _clut_offset(icc)
    vals = np.frombuffer(icc[c:c + n ** 3 * 6], dtype=">u2").astype(np.float64) / 65535.0
    return vals.reshape(n, n, n, 3).transpose(2, 1, 0, 3).reshape(-1, 3)


# ----------------------------------------------------------------- public
def build_lut_preset(table: np.ndarray, name: str) -> bytes:
    """table: (n^3, 3) in .cube order (n = 33 or 65). name: shown in AE as 'Using: <name>.cube'."""
    n = round(len(table) ** (1 / 3))
    assert table.shape == (n ** 3, 3) and 2 <= n <= 255
    with open(TEMPLATE_PATH, "rb") as f:
        tree = parse(f.read())
    # 1. Swap CLUT inside the embedded ICC profile.
    sdat = _sdat(tree)
    data = bytearray(sdat[1])
    size = struct.unpack(">I", data[SDAT_ICC_OFFSET:SDAT_ICC_OFFSET + 4])[0]
    icc = _resize_clut(bytearray(data[SDAT_ICC_OFFSET:SDAT_ICC_OFFSET + size]), n)
    c, _ = _clut_offset(icc)
    clut = np.clip(table, 0, 1).reshape(n, n, n, 3).transpose(2, 1, 0, 3).reshape(-1)  # R slowest
    icc[c:c + n ** 3 * 6] = np.round(clut * 65535).astype(">u2").tobytes()
    _set_desc(icc, name + ".cube")
    _fix_profile_id(icc)
    data = data[:SDAT_ICC_OFFSET] + icc + data[SDAT_ICC_OFFSET + size:]
    struct.pack_into(">I", data, SDAT_ICC_SIZE, len(icc))
    # 2. Write back (same size) and rename the LUT parameter label.
    for parent in _walk(tree[2]):
        if isinstance(parent, list):
            for i, ch in enumerate(parent[2]):
                if ch is sdat:
                    parent[2][i] = (b"sdat", bytes(data))
                elif isinstance(ch, tuple) and ch[0] == b"tdsn" and b"Using: " in ch[1]:
                    label = ("Using: %s.cube" % name).encode("utf-8")
                    parent[2][i] = (b"tdsn", b"Utf8" + struct.pack(">I", len(label)) + label)
    return serialize(tree)


def write_lut_preset(path: str, table: np.ndarray, name: str) -> None:
    blob = build_lut_preset(table, name)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, path)

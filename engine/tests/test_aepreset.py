import hashlib
import struct

import numpy as np

from peniruwarna_engine import aepreset
from peniruwarna_engine import lut as lutmod


def test_rifx_round_trip_is_byte_identical():
    raw = open(aepreset.TEMPLATE_PATH, "rb").read()
    assert aepreset.serialize(aepreset.parse(raw)) == raw


def test_preset_embeds_lut_clut_exactly():
    table = np.random.default_rng(0).random((33 ** 3, 3))
    blob = aepreset.build_lut_preset(table, "shot_010_match")
    np.testing.assert_allclose(aepreset.read_clut(blob), table, atol=1 / 65535 + 1e-9)


def test_icc_profile_id_is_valid_md5():
    blob = aepreset.build_lut_preset(lutmod.grid(33), "x")
    icc = aepreset.extract_icc(blob)
    p = bytearray(icc)
    p[44:48] = p[64:68] = b"\0" * 4
    p[84:100] = b"\0" * 16
    assert hashlib.md5(p).digest() == icc[84:100]
    assert struct.unpack(">I", icc[:4])[0] == len(icc)


def test_display_name_is_rewritten_and_sizes_consistent():
    blob = aepreset.build_lut_preset(lutmod.grid(33), "shot_010_match")
    assert b"Using: shot_010_match.cube" in blob
    assert b"PWPROBE" not in blob
    # RIFX size field covers the chunk; the XMP trailer is kept after it.
    tree = aepreset.parse(blob)
    assert struct.unpack(">I", blob[4:8])[0] == len(blob) - 8 - len(tree[3])
    aepreset.serialize(aepreset.parse(blob))  # re-parses cleanly


def test_write_preset_next_to_cube(tmp_out):
    p = tmp_out / "a_match.ffx"
    aepreset.write_lut_preset(str(p), lutmod.grid(33), "a_match")
    assert p.exists() and p.read_bytes()[:4] == b"RIFX"

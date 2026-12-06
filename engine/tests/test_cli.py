"""Contract tests: real CLI subprocess, envelope + data validated against contracts/*.schema.json."""
import json
import os
import subprocess
import sys

import pytest

from conftest import PALETTE_DIR, REPO, fixture
from peniruwarna_engine import contract

ENGINE_DIR = REPO / "engine"


def cli(command, req=None, raw=None):
    p = subprocess.run([sys.executable, "-m", "peniruwarna_engine", command], cwd=ENGINE_DIR,
                       input=raw if raw is not None else json.dumps(req or {}),
                       capture_output=True, text=True, timeout=120)
    env = json.loads(p.stdout)  # stdout must be exactly one JSON document
    assert contract.validate(env, "engine", "Envelope") == []
    return p.returncode, env


def test_color_spaces():
    code, env = cli("color-spaces")
    assert code == 0 and env["ok"]
    assert contract.validate(env["data"], "engine", "ColorSpacesData") == []
    schema_logs = contract.load("engine")["$defs"]["ColorSpace"]["properties"]["log"]["enum"]
    assert [l["id"] for l in env["data"]["logs"]] == schema_logs


def test_analyze_reference_contract():
    code, env = cli("analyze-reference", {"path": fixture("images (3).jpeg")})
    assert code == 0
    assert contract.validate(env["data"], "engine", "ReferenceAnalysis") == []
    assert env["data"]["detectedKind"] == "palette_card"


def test_list_references_library():
    code, env = cli("list-references", {"dir": str(PALETTE_DIR)})
    assert code == 0
    assert contract.validate(env["data"], "engine", "ListReferencesData") == []
    kinds = {i["name"]: i["detectedKind"] for i in env["data"]["items"]}
    assert kinds["images (4).jpeg"] == "film_still" and kinds["images.jpeg"] == "palette_card"


def test_match_contract(tmp_out):
    req = {"source": {"framePath": fixture("images (6).jpeg"), "colorSpace": {"log": "rec709", "gamut": "rec709"}},
           "reference": {"path": fixture("images (2).jpeg")},
           "options": {"strength": 0.7, "separateSkin": True, "protectSkin": True},
           "output": {"dir": str(tmp_out), "name": "boy_grade", "previewPath": str(tmp_out / "p.png")}}
    code, env = cli("match", req)
    assert code == 0, env["error"]
    assert contract.validate(env["data"], "engine", "GradeRecipe") == []
    assert os.path.exists(env["data"]["layers"]["filmMatch"]["lutPath"])
    assert os.path.exists(tmp_out / "p.png")


@pytest.mark.parametrize("req,code_expected", [
    ({"path": ""}, "BAD_REQUEST"),
    ({"path": "/nope.png"}, "FILE_NOT_FOUND"),
    ({"path": __file__}, "UNSUPPORTED_IMAGE"),
    ({"path": "x.png", "kind": "poster"}, "BAD_REQUEST"),
    ({"path": "x.png", "evil": 1}, "BAD_REQUEST"),
])
def test_errors_are_enveloped(req, code_expected):
    code, env = cli("analyze-reference", req)
    assert code == 1 and env["ok"] is False and env["error"]["code"] == code_expected


def test_bad_json_and_unknown_command():
    code, env = cli("match", raw="{not json")
    assert code == 1 and env["error"]["code"] == "BAD_REQUEST"
    p = subprocess.run([sys.executable, "-m", "peniruwarna_engine", "explode"], cwd=ENGINE_DIR, input="{}",
                       capture_output=True, text=True)
    assert json.loads(p.stdout)["error"]["code"] == "BAD_REQUEST"


def test_match_rejects_bad_name_and_strength(tmp_out):
    base = {"source": {"framePath": "a.png", "colorSpace": {"log": "slog3", "gamut": "sgamut3cine"}},
            "reference": {"path": "b.png"},
            "options": {"strength": 1.5, "separateSkin": True, "protectSkin": True},
            "output": {"dir": str(tmp_out), "name": "../../etc/x"}}
    code, env = cli("match", base)
    assert env["error"]["code"] == "BAD_REQUEST"
    assert "strength" in env["error"]["message"] and "name" in env["error"]["message"]


def test_preflight_contract_standalone_and_cli():
    # Standalone on the bare system interpreter (stdlib only) and through the engine CLI.
    for args in ([sys.executable, str(ENGINE_DIR / "peniruwarna_engine" / "preflight.py")],):
        out = json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)
        assert contract.validate(out, "preflight", "Report") == []
    code, env = cli("preflight")
    assert code == 0 and contract.validate(env["data"], "preflight", "Report") == []
    ids = {c["id"] for c in env["data"]["checks"]}
    assert {"venv", "engine_deps", "face_model", "cep_link", "ae_script_files"} <= ids

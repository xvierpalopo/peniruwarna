"""CLI: python -m peniruwarna_engine <command> [--request FILE]

Reads one JSON request (stdin or --request), prints one Envelope JSON to stdout.
Contract: contracts/engine.schema.json (peniruwarna.engine/1).
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

CONTRACT = "peniruwarna.engine/1"
REQUEST_DEFS = {
    "preflight": None,
    "color-spaces": "ColorSpacesRequest",
    "analyze-reference": "AnalyzeReferenceRequest",
    "list-references": "ListReferencesRequest",
    "match": "MatchRequest",
}


def _envelope(command, ok, data, warnings, error, t0):
    return {"contract": CONTRACT, "ok": ok, "command": command, "data": data, "warnings": warnings,
            "error": error, "timingMs": round((time.perf_counter() - t0) * 1000, 1)}


def handle(command: str, req: dict) -> dict:
    """Pure dispatcher (also used by tests). Never raises."""
    t0 = time.perf_counter()
    from .errors import EngineError
    try:
        if command not in REQUEST_DEFS:
            raise EngineError("BAD_REQUEST", "Unknown command: %s" % command,
                              "One of: " + ", ".join(REQUEST_DEFS))
        if command == "preflight":
            from . import preflight
            return _envelope(command, True, preflight.run(preflight_repo()), [], None, t0)
        from . import contract
        errs = contract.validate(req, "engine", REQUEST_DEFS[command])
        if errs:
            raise EngineError("BAD_REQUEST", "; ".join(errs[:5]))
        from . import colorspace, grade
        warnings = []
        if command == "color-spaces":
            data = colorspace.catalog()
        elif command == "analyze-reference":
            data = grade.analyze_reference(req["path"], req.get("kind", "auto"))[1]
        elif command == "list-references":
            data = grade.list_references(req["dir"])
        else:
            data, warnings = grade.run_match(req)
        return _envelope(command, True, data, warnings, None, t0)
    except EngineError as e:
        return _envelope(command, False, None, [], e.to_dict(), t0)
    except ImportError as e:
        return _envelope(command, False, None, [], {"code": "DEPENDENCY_MISSING", "message": str(e),
                                                    "hint": "Run ./setup.sh"}, t0)
    except Exception as e:  # noqa: BLE001 - boundary: always answer with an Envelope
        return _envelope(command, False, None, [], {"code": "ENGINE_FAILURE",
                                                    "message": "%s: %s" % (type(e).__name__, e), "hint": None}, t0)


def preflight_repo():
    return os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        sys.stderr.write(__doc__)
        return 2
    command = argv[0]
    raw = "{}"
    if len(argv) == 3 and argv[1] == "--request":
        with open(argv[2], encoding="utf-8") as f:
            raw = f.read()
    elif not sys.stdin.isatty():
        raw = sys.stdin.read() or "{}"
    try:
        req = json.loads(raw)
    except json.JSONDecodeError as e:
        t0 = time.perf_counter()
        env = _envelope(command, False, None, [], {"code": "BAD_REQUEST", "message": "Invalid JSON: %s" % e,
                                                   "hint": None}, t0)
    else:
        env = handle(command, req if isinstance(req, dict) else {"_": req})
    sys.stdout.write(json.dumps(env, allow_nan=False) + "\n")
    return 0 if env["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

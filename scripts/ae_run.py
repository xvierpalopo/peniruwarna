#!/usr/bin/env python3
"""Dev driver: run one peniruwarna.jsx command inside a running After Effects 2025.

  python3 scripts/ae_run.py ping
  python3 scripts/ae_run.py getContext
  python3 scripts/ae_run.py createGrade '{"layer": {...}, "recipe": {...}}'
  python3 scripts/ae_run.py --eval 'app.project.numItems'      # raw ExtendScript expression

Uses AppleScript DoScriptFile (DoScript only returns "0" in AE 25), so the JSX
writes its response to a temp file that this script prints. Stdlib only.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
CORE = os.path.join(ROOT, "cep", "jsx", "peniruwarna.jsx")
APP = os.environ.get("PENIRUWARNA_AE_APP", "Adobe After Effects 2025")


def _js_str(s):
    return json.dumps(s)  # JSON string literal is a valid ES3 string literal


def run_jsx(body: str, timeout: int = 120) -> str:
    tmp = tempfile.mkdtemp(prefix="pw_ae_")
    out = os.path.join(tmp, "out.json")
    script = os.path.join(tmp, "run.jsx")
    with open(script, "w", encoding="utf-8") as f:
        f.write("$.evalFile(new File(%s));\n" % _js_str(CORE))
        f.write("var __r; try { __r = (function(){ %s })(); } catch (e) { __r = 'JSX_ERROR ' + e + ' line ' + e.line; }\n" % body)
        f.write("var __f = new File(%s); __f.encoding = 'UTF-8'; __f.open('w'); __f.write(String(__r)); __f.close();\n"
                % _js_str(out))
    subprocess.run(["osascript", "-e", "with timeout of %d seconds" % timeout,
                    "-e", 'tell application "%s" to DoScriptFile %s' % (APP, _js_str(script)),
                    "-e", "end timeout"], capture_output=True, text=True, timeout=timeout + 10)
    for _ in range(50):
        if os.path.exists(out):
            break
        time.sleep(0.1)
    with open(out, encoding="utf-8") as f:
        return f.read()


def dispatch(command: str, args=None, timeout=120) -> dict:
    req = json.dumps({"command": command, "args": args or {}})
    raw = run_jsx("return peniruwarna_dispatch(%s);" % _js_str(req), timeout)
    return json.loads(raw)


def main(argv):
    if len(argv) >= 2 and argv[0] == "--eval":
        print(run_jsx("return String(%s);" % argv[1]))
        return 0
    if not argv:
        print(__doc__)
        return 2
    args = json.loads(argv[1]) if len(argv) > 1 else {}
    res = dispatch(argv[0], args)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Pre-flight dependency check -> JSON on stdout (contract: peniruwarna.preflight/1).

Standard library ONLY: it must run on a bare system python3 even when .venv
is missing or broken, so the panel can tell a new user what to fix.
Run: python3 engine/peniruwarna_engine/preflight.py [--repo PATH]
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

CONTRACT = "peniruwarna.preflight/1"
MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
EXT_ID = "peniruwarna"
CEP_EXT_DIR = os.path.expanduser("~/Library/Application Support/Adobe/CEP/extensions")
AE_APP = "/Applications/Adobe After Effects 2025"
AE_PREFS_DIR = os.path.expanduser("~/Library/Preferences/Adobe/After Effects")


def _check(cid, label, required, status, detail, fix=None):
    return {"id": cid, "label": label, "required": required, "status": status,
            "detail": detail, "fix": fix}


def _run(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, "", str(e)


def check_python():
    """Best Python >= 3.11 on this Mac (the one setup.sh would pick), not the caller."""
    if sys.version_info >= (3, 11):
        v = sys.version_info
        return _check("python_runtime", "Python runtime", True, "ok",
                      "%d.%d.%d at %s" % (v[0], v[1], v[2], sys.executable))
    for name in ("python3.14", "python3.13", "python3.12", "python3.11"):
        path = shutil.which(name)
        if path:
            code, out, _ = _run([path, "-c", "import sys;print('%d.%d.%d'%sys.version_info[:3])"])
            if code == 0:
                return _check("python_runtime", "Python runtime", True, "ok", "%s at %s" % (out, path))
    return _check("python_runtime", "Python runtime", True, "missing",
                  "only Python %d.%d found" % sys.version_info[:2],
                  "Install Python 3.14 from python.org, then run ./setup.sh")


def check_venv_and_deps(repo):
    vpy = os.path.join(repo, ".venv", "bin", "python")
    if not os.path.exists(vpy):
        return [_check("venv", "Project virtualenv (.venv)", True, "missing", vpy, "./setup.sh"),
                _check("engine_deps", "Engine packages (numpy, OpenCV)", True, "missing",
                       "no .venv", "./setup.sh")]
    code, out, err = _run([vpy, "-c",
                           "import sys,numpy,cv2;cv2.FaceDetectorYN;"
                           "print('%d.%d.%d'%sys.version_info[:3],numpy.__version__,cv2.__version__)"])
    venv = _check("venv", "Project virtualenv (.venv)", True, "ok" if code != 127 else "error",
                  vpy, None if code != 127 else "./setup.sh")
    if code == 0:
        pyv, npv, cvv = out.split()
        deps = _check("engine_deps", "Engine packages (numpy, OpenCV)", True, "ok",
                      "python %s, numpy %s, opencv %s" % (pyv, npv, cvv))
    else:
        deps = _check("engine_deps", "Engine packages (numpy, OpenCV)", True, "missing",
                      (err.splitlines() or ["import failed"])[-1], "./setup.sh")
    return [venv, deps]


def check_model(repo):
    path = os.path.join(repo, "engine", "models", MODEL_NAME)
    if not os.path.exists(path):
        return _check("face_model", "Face detector model (YuNet)", True, "missing", path,
                      "git checkout engine/models/" + MODEL_NAME)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    ok = digest == MODEL_SHA256
    return _check("face_model", "Face detector model (YuNet)", True, "ok" if ok else "error",
                  path if ok else "sha256 mismatch: " + digest,
                  None if ok else "git checkout engine/models/" + MODEL_NAME)


def check_after_effects():
    ok = os.path.isdir(AE_APP)
    return _check("after_effects", "Adobe After Effects 2025", True, "ok" if ok else "missing",
                  AE_APP, None if ok else "Install After Effects 2025 from Creative Cloud")


def check_csxs_debug():
    out = []
    for ver in ("11", "12"):
        code, val, _ = _run(["defaults", "read", "com.adobe.CSXS." + ver, "PlayerDebugMode"])
        ok = code == 0 and val.strip() == "1"
        out.append(_check("csxs_debug_" + ver, "Unsigned panels allowed (CSXS.%s)" % ver,
                          ver == "12", "ok" if ok else "missing",
                          "PlayerDebugMode=%s" % (val or "unset"),
                          None if ok else "defaults write com.adobe.CSXS.%s PlayerDebugMode 1" % ver))
    return out


def check_cep_link(repo):
    link = os.path.join(CEP_EXT_DIR, EXT_ID)
    want = os.path.realpath(os.path.join(repo, "cep"))
    if not os.path.exists(link):
        return _check("cep_link", "Panel installed in After Effects", True, "missing", link,
                      "./scripts/link-extension.sh")
    ok = os.path.realpath(link) == want
    return _check("cep_link", "Panel installed in After Effects", True, "ok" if ok else "error",
                  "%s -> %s" % (link, os.path.realpath(link)),
                  None if ok else "./scripts/link-extension.sh --force")


def _ae_version():
    """'25.3' from the installed app bundle (prefs live in a folder per minor version)."""
    plist = os.path.join(AE_APP, "Adobe After Effects 2025.app", "Contents", "Info")
    code, out, _ = _run(["defaults", "read", plist, "CFBundleShortVersionString"])
    return ".".join(out.split(".")[:2]) if code == 0 and out else None


def check_ae_script_permission():
    ver = _ae_version()
    files = glob.glob(os.path.join(AE_PREFS_DIR, ver or "25.*", "Adobe After Effects * Prefs.txt"))
    files = [f for f in files if f.endswith(" Prefs.txt")]
    if not files:
        return _check("ae_script_files", "AE: scripts may write files", True, "warn",
                      "AE %s prefs not found (open AE once)" % (ver or "2025"),
                      "AE > Settings > Scripting & Expressions > Allow Scripts to Write Files and Access Network")
    newest = sorted(files)[-1]
    with open(newest, encoding="utf-8", errors="replace") as f:
        m = re.search(r'"Pref_SCRIPTING_FILE_NETWORK_SECURITY"\s*=\s*"?(\d+)"?', f.read())
    val = m.group(1) if m else None
    ok = val is not None and int(val) == 1
    return _check("ae_script_files", "AE: scripts may write files", True, "ok" if ok else "missing",
                  "%s: %s" % (os.path.basename(newest), val if val is not None else "unset"),
                  None if ok else "AE > Settings > Scripting & Expressions > tick 'Allow Scripts to Write "
                                  "Files and Access Network', then quit AE once so it saves the setting")


def run(repo):
    checks = [check_python()]
    checks += check_venv_and_deps(repo)
    checks += [check_model(repo), check_after_effects()]
    checks += check_csxs_debug()
    checks += [check_cep_link(repo), check_ae_script_permission()]
    summary = {s: sum(1 for c in checks if c["status"] == s) for s in ("ok", "missing", "warn", "error")}
    ready = all(c["status"] == "ok" for c in checks if c["required"])
    return {"contract": CONTRACT, "ready": ready, "repo": repo, "checks": checks, "summary": summary}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    repo = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if len(argv) == 2 and argv[0] == "--repo":
        repo = os.path.realpath(argv[1])
    json.dump(run(repo), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env bash
# peniruwarna one-shot setup (macOS Apple Silicon).
#   ./setup.sh            create/refresh .venv + deps, then print pre-flight JSON
#   ./setup.sh --link     also symlink the CEP panel into ~/Library/.../CEP/extensions
#   ./setup.sh --test     also run the Python test suite
# Override the interpreter with PENIRUWARNA_PYTHON=/path/to/python3.x
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv"
DO_LINK=0; DO_TEST=0
for arg in "$@"; do
  case "$arg" in
    --link) DO_LINK=1 ;;
    --test) DO_TEST=1 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '[setup] %s\n' "$*" >&2; }

# 1. Pick a Python: 3.14 preferred, fall back to the newest 3.11+ found.
pick_python() {
  if [[ -n "${PENIRUWARNA_PYTHON:-}" ]]; then echo "$PENIRUWARNA_PYTHON"; return; fi
  for c in python3.14 python3.13 python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      command -v "$c"; return
    fi
  done
  return 1
}
PY="$(pick_python)" || { log "Python >= 3.11 not found. Install Python 3.14 from python.org."; exit 1; }
PY_VER="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
log "using $PY ($PY_VER)"

# 2. (Re)create the venv when missing or built with another minor version.
if [[ -x "$VENV/bin/python" ]]; then
  VENV_VER="$("$VENV/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo none)"
  if [[ "$VENV_VER" != "$PY_VER" ]]; then
    log "venv is Python $VENV_VER, expected $PY_VER: recreating"
    rm -rf "$VENV"
  fi
fi
[[ -x "$VENV/bin/python" ]] || { log "creating .venv"; "$PY" -m venv "$VENV"; }

# 3. Install pinned deps from binary wheels only (no surprise source builds).
install_deps() {
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  "$VENV/bin/python" -m pip install --quiet --only-binary=:all: -r engine/requirements-dev.txt
}
if ! install_deps; then
  # A wheel is missing for this Python: retry once on an older interpreter.
  for c in python3.13 python3.12 python3.11; do
    if command -v "$c" >/dev/null 2>&1 && [[ "$(command -v "$c")" != "$PY" ]]; then
      log "wheel install failed on $PY_VER, retrying with $c"
      rm -rf "$VENV"; "$c" -m venv "$VENV"
      install_deps && break
    fi
  done
fi

# 4. Optional extras.
[[ $DO_LINK -eq 1 ]] && bash "$ROOT/scripts/link-extension.sh" >&2
if [[ $DO_TEST -eq 1 ]]; then
  log "running tests"
  (cd "$ROOT/engine" && "$VENV/bin/python" -m pytest -q) >&2
fi

# 5. Pre-flight report (stdout = JSON only).
exec "$VENV/bin/python" "$ROOT/engine/peniruwarna_engine/preflight.py"

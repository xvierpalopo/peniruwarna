#!/usr/bin/env bash
# Symlink ./cep into the per-user CEP extensions folder so AE 2025 loads it.
#   ./scripts/link-extension.sh           create link (refuses to replace a real folder)
#   ./scripts/link-extension.sh --force   replace an existing link pointing elsewhere
#   ./scripts/link-extension.sh --unlink  remove the link
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/cep"
DEST_DIR="$HOME/Library/Application Support/Adobe/CEP/extensions"
DEST="$DEST_DIR/peniruwarna"

if [[ "${1:-}" == "--unlink" ]]; then
  [[ -L "$DEST" ]] && rm "$DEST" && echo "unlinked $DEST"; exit 0
fi
mkdir -p "$DEST_DIR"
if [[ -L "$DEST" ]]; then
  if [[ "$(readlink "$DEST")" == "$SRC" ]]; then echo "already linked: $DEST -> $SRC"; exit 0; fi
  [[ "${1:-}" == "--force" ]] || { echo "link exists -> $(readlink "$DEST"); use --force" >&2; exit 1; }
  rm "$DEST"
elif [[ -e "$DEST" ]]; then
  echo "refusing: $DEST is a real folder, move it away first" >&2; exit 1
fi
ln -s "$SRC" "$DEST"
echo "linked $DEST -> $SRC"
for v in 11 12; do
  [[ "$(defaults read com.adobe.CSXS.$v PlayerDebugMode 2>/dev/null || true)" == "1" ]] ||
    echo "note: run 'defaults write com.adobe.CSXS.$v PlayerDebugMode 1' to allow unsigned panels" >&2
done
echo "restart After Effects, then Window > Extensions > peniruwarna"

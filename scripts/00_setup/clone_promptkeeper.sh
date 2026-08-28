#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-third_party/PromptKeeper}"
REPO="${PROMPTKEEPER_REPO:-https://github.com/SamuelGong/PromptKeeper.git}"
COMMIT="${PROMPTKEEPER_COMMIT:-c3b75286512f0d325e791bdea4897bbd5b3f9869}"

if [ -e "$DEST" ] && [ ! -d "$DEST/.git" ]; then
  echo "ERROR: $DEST exists but is not a Git checkout." >&2
  exit 2
fi

if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$(dirname "$DEST")"
  git clone "$REPO" "$DEST"
fi

git -C "$DEST" fetch --tags origin
git -C "$DEST" checkout --detach "$COMMIT"

echo "PromptKeeper checkout ready: $DEST"
echo "Commit: $(git -C "$DEST" rev-parse HEAD)"

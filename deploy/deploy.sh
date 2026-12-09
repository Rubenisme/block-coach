#!/usr/bin/env bash
# Deploy the committed HEAD to a server: ./deploy/deploy.sh <ssh-host>
# The server needs no access to the repository: the code is packed here and copied over SSH.
set -euo pipefail
HOST=${1:?usage: ./deploy/deploy.sh <ssh-host>}
cd "$(git rev-parse --show-toplevel)"
if ! git diff --quiet HEAD; then
  echo "Commit your changes first: only HEAD is deployed." >&2
  exit 1
fi
REV=$(git rev-parse --short HEAD)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
echo "$REV" > "$TMP/VERSION"
git archive --format=tar -o "$TMP/release.tar" HEAD src deploy pyproject.toml README.md
tar -r -f "$TMP/release.tar" -C "$TMP" VERSION
scp -q "$TMP/release.tar" "$HOST:/tmp/blockcoach-$REV.tar"
ssh "$HOST" "sudo bash -s -- /tmp/blockcoach-$REV.tar" < deploy/remote-install.sh

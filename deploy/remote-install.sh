#!/usr/bin/env bash
# Runs on the server as root (via deploy.sh). Installs one release from a tarball.
set -euo pipefail
TARBALL=$1
ROOT=/opt/blockcoach
SRC=$(mktemp -d)
trap 'rm -rf "$SRC" "$TARBALL"' EXIT
tar -x -f "$TARBALL" -C "$SRC"
mkdir -p "$ROOT"
[ -x "$ROOT/venv/bin/python" ] || python3.12 -m venv "$ROOT/venv"
# Check the actual binary on the server before replacing the installed package.
"$ROOT/venv/bin/python" -c '
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.blockcoach_abi()
' "$SRC/src/blockcoach/engine/_rollout.so"
"$ROOT/venv/bin/pip" install --quiet --disable-pip-version-check "$SRC"
"$ROOT/venv/bin/python" -c '
from blockcoach.engine.rollout import simulate, Dealer
if simulate([0], Dealer(), [0], 1, workers=1)[0, 0, 0] != 1:
    raise RuntimeError("Rust rollout smoke test failed")'
install -m 0644 "$SRC/deploy/blockcoach.service" /etc/systemd/system/blockcoach.service
cp "$SRC/VERSION" "$ROOT/VERSION"
systemctl daemon-reload
systemctl enable --quiet blockcoach
systemctl restart blockcoach
for _ in $(seq 1 30); do
  curl -fsS -o /dev/null http://127.0.0.1:8090/api/reviews 2>/dev/null && { echo "blockcoach $(cat "$ROOT/VERSION") is up"; exit 0; }
  sleep 1
done
echo "blockcoach did not come up; see: journalctl -u blockcoach -n 50" >&2
exit 1

#!/usr/bin/env bash
# Builds the fast simulation and puts it where blockcoach looks for it.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
# Use the platform baseline so a build machine with newer CPU features
# can deploy to an older machine of the same architecture.
export RUSTFLAGS=""
export CARGO_TARGET_DIR="$PWD/target"
cargo build --release --locked --quiet
OUT=../src/blockcoach/engine/_rollout.so
# Replace by renaming: a program that has the old file loaded keeps working.
TMP=$(mktemp "$OUT.XXXXXX")
trap 'rm -f "$TMP"' EXIT
install -m 755 target/release/libblockcoach_rollout.so "$TMP"
mv -f "$TMP" "$OUT"

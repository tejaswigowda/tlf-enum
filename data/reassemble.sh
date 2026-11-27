#!/usr/bin/env bash
# rebuild each file from its parts and verify against SHA256SUMS
set -euo pipefail
for f in level8.npz pairs_in_8.bin counts_8.bin; do cat "$f".part-* > "$f"; done
sha256sum -c --ignore-missing SHA256SUMS

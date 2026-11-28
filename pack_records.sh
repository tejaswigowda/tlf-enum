#!/usr/bin/env bash
# Pack tlenum --write records into release-sized parts (< 2 GiB each, GitHub's per-asset limit).
# usage: bash pack_records.sh run9w n9_records      -> dist/n9_records.zst.part000 ... + SHA256SUMS + MANIFEST.txt
# restore: cat n9_records.zst.part* | zstd -d --long=27 > n9_records.bin   (one concatenated records file)
set -euo pipefail
RUN=${1:?run dir}; NAME=${2:?asset name}; PART=${PART:-1900M}; LEVEL=${LEVEL:-12}
mkdir -p dist
files=$(ls "$RUN"/records_*.bin | sort)
nrec=$(( $(cat $files | wc -c) / 96 ))
if command -v zstd >/dev/null; then
  ext=zst; cat $files | zstd -T0 -"$LEVEL" --long=27 -q -c | split -b "$PART" -d -a 3 - "dist/$NAME.$ext.part"
  restore="cat $NAME.$ext.part* | zstd -d --long=27 > $NAME.bin"
else
  ext=xz;  cat $files | xz -6 -T0 -c | split -b "$PART" -d -a 3 - "dist/$NAME.$ext.part"
  restore="cat $NAME.$ext.part* | xz -d > $NAME.bin"
fi
rawsha=$(cat $files | sha256sum | cut -d' ' -f1)
( cd dist && sha256sum $NAME.$ext.part* > SHA256SUMS )
cat > dist/MANIFEST.txt <<EOF
$NAME: $nrec records, $(cat $files | wc -c) bytes uncompressed, sha256 $rawsha
record (little-endian, 96 bytes): uint32 a, uint32 b, int64 T, int64 w[10]
F = B || A  (B = x_last=0 half, A = x_last=1 half), A and B are indices into the parent level .tlv
every record is a verified integer realization: F(x) = 1  iff  w.x >= T
restore:  $restore
check:    sha256sum -c SHA256SUMS ; sha256sum $NAME.bin  (should be $rawsha)
rebuild:  mkdir r && mv $NAME.bin r/records_000000000.bin && python3 records_to_level.py <parent>.tlv r
EOF
ls -lh dist; cat dist/MANIFEST.txt

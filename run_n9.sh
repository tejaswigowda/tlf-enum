#!/usr/bin/env bash
# Validate the GPU build on n = 7 and n = 8, then run n = 9 (resumable).
# needs level6.npz, level7.npz, level8.npz and counts_8.bin from the first session in this folder
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${THREADS:-$(getconf _NPROCESSORS_ONLN)}      # OpenMP threads for the LP stage
echo "OpenMP threads: $OMP_NUM_THREADS"
make tlenum tlenum_cpu
for m in 6 7 8; do [ -f level$m.tlv ] || python3 prep_level.py $m; done
for m in 6 7; do                                   # self-checks: must print MATCH twice each
  rm -rf val$m; ./tlenum --level level$m.tlv --out val$m | tee val$m.log | grep -E "check"
  [ "$(grep -c MATCH val$m.log)" = 2 ] || { echo "VALIDATION FAILED at level $m: see val$m.log"; exit 1; }
done
echo "GPU build validated on n = 7 and n = 8"
WRITE_FLAG=""; [ "${WRITE:-0}" = 1 ] && WRITE_FLAG="--write"
./tlenum --level level8.tlv --counts counts_8.bin --out run9 $WRITE_FLAG ${RANGE:+--range $RANGE} 2>&1 | tee -a run9.log
python3 finalize.py --level level8.tlv --out run9 | tee run9_final.txt

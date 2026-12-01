#!/usr/bin/env bash
# One session of the n = 10 campaign on a node with NGPU GPUs (default 4). Safe to run again and again:
# every finished batch is recorded, and each run continues where the last one stopped.
#
#   MINUTES=230 bash run_n10.sh          # a 4-hour booking: stop starting new batches after ~230 min
#   LEVEL=9 ...                          # default; LEVEL=8 runs the n = 9 validation (gate G0') the same way
#
# First run: builds the level snapshot (CPU, ~15-30 min), then starts the shards.
set -euo pipefail
cd "$(dirname "$0")"
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}; NGPU=${NGPU:-1}; [ "$NGPU" -ge 1 ] || NGPU=1
MINUTES=${MINUTES:-110}; LEVEL=${LEVEL:-9}; ABATCH=${ABATCH:-256}
CORES=$(nproc); THREADS=$(( CORES / NGPU )); [ $THREADS -ge 1 ] || THREADS=1
SNAP=${SNAP:-level${LEVEL}.snap}; OUT=${OUT:-run$((LEVEL + 1))}
BIN=${BIN:-./tlenum}
[ -x "$BIN" ] || make tlenum

if [ ! -f "$SNAP" ]; then
  echo "== building $SNAP (one time)"
  if [ "$LEVEL" = 9 ]; then SRC="--parent level8.tlv --records ${RECORDS:-run9w}"; else SRC="--level level${LEVEL}.tlv"; fi
  OMP_NUM_THREADS=$CORES ./tlenum_cpu $SRC --index --save-snapshot "$SNAP"
fi

echo "== $(date '+%F %T')  level $LEVEL -> $((LEVEL + 1)): $NGPU GPUs x $THREADS threads, stop after $MINUTES min, output ${OUT}_s*"
pids=()
for ((g = 0; g < NGPU; g++)); do
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=$THREADS OMP_PROC_BIND=close \
    nohup "$BIN" --snapshot "$SNAP" --index --waves --abatch "$ABATCH" --shard $g/$NGPU \
    --stop-after "$MINUTES" --out "${OUT}_s$g" >> "${OUT}_s$g.log" 2>&1 &
  pids+=($!)
done
echo "   started: ${pids[*]}   (follow with: tail -f ${OUT}_s0.log ; progress: python3 status_n10.py ${OUT}_s*)"
wait
echo "== $(date '+%F %T')  session finished"
python3 status_n10.py "${OUT}"_s*

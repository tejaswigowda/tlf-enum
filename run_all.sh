#!/usr/bin/env bash
# Four-hour A100 session: level 8, exact n = 9 pair count, n = 9 stage rates, n = 8 column of Table 4.1.
# Each step is skipped if its output already exists, so the script can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results logs
PROCS=${PROCS:-$(nproc)}
echo "host: $(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GB RAM; using $PROCS processes" | tee logs/host.txt
nvidia-smi --query-gpu=name,memory.total --format=csv | tee -a logs/host.txt
python3 -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)" | tee -a logs/host.txt

step() { echo; echo "=== $1   ($(date +%H:%M:%S))"; }

step "1/5 build levels 1-8 with realizations (~100 core-minutes / $PROCS cores)"
[ -f level8.npz ] || python3 build_level.py 8 --procs "$PROCS" 2>&1 | tee logs/build.txt

step "2/5 GPU pair counter: compile, validate on level 7, run on level 8"
python3 prep_pairs.py 7
[ -f pairs_in_8.bin ] || python3 prep_pairs.py 8
if command -v nvcc >/dev/null; then
  nvcc -O3 -arch=sm_80 -o pairs pairs.cu
  RUN="./pairs"
else
  echo "nvcc not found: using CuPy fallback (pip install cupy-cuda12x)"
  RUN="python3 pairs_cupy.py"
fi
$RUN pairs_in_7.bin counts_7.bin | tee logs/pairs7.txt
grep -q "candidate pairs for level 8: 7087744 " logs/pairs7.txt || { echo "VALIDATION FAILED: expected 7087744"; exit 1; }
echo "level-7 validation passed (7,087,744)"
[ -f counts_8.bin ] || $RUN pairs_in_8.bin counts_8.bin | tee logs/pairs8.txt
cp logs/pairs8.txt results/

step "3/5 n = 9 stage rates from ${SAMPLES:-3000} random A's"
python3 sample9.py --level 8 --samples "${SAMPLES:-3000}" --procs "$PROCS" 2>&1 | tee logs/sample9.txt

step "4/5 n = 8 column: cascades, chain-shaped and 2008 rules exhaustive; extensions on ${EXT_SAMPLE:-20000} samples"
python3 column8.py --level 8 --paper-sample 0 --ext-sample "${EXT_SAMPLE:-20000}" --procs "$PROCS" 2>&1 | tee logs/column8.txt

step "5/5 package results"
cp logs/*.txt results/ 2>/dev/null || true
tar czf results.tar.gz results
echo "done: send back results.tar.gz   ($(date +%H:%M:%S))"

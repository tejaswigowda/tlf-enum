#!/bin/bash
#SBATCH -p htc -N 1 -c 128 --mem=300G -t 4:00:00 -o logs/job_%j.out
# n=10 pruning campaign: P processes x T threads per node; each claims a free shard of K
K=${K:-64}; P=${P:-8}; T=${T:-16}
cd /scratch/tlingego/tlf-enum
mkdir -p n10p locks logs
mins_left(){ local t=$(squeue -h -j $SLURM_JOB_ID -o %L) d=0 a b c
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r a b c <<<"$t"; [ -z "$c" ] && { c=$b; b=$a; a=0; }
  echo $(( d*1440 + 10#$a*60 + 10#$b )); }
take(){ mkdir locks/s$1 2>/dev/null && echo $SLURM_JOB_ID > locks/s$1/job; }
claim(){ for i in $(seq 0 $((K-1))); do
    [ -e n10p/s$i/DONE ] && continue
    if take $i; then echo $i; return; fi
    j=$(cat locks/s$i/job 2>/dev/null); [ -z "$j" ] && continue
    st=$(sacct -n -X -j $j -o State 2>/dev/null | awk '{print $1}' | head -1)
    case "$st" in ""|RUNNING|PENDING|REQUEUED|RESIZING|SUSPENDED) continue;; esac
    mv locks/s$i locks/stale.$i.$$ 2>/dev/null && rm -rf locks/stale.$i.$$ && take $i && { echo $i; return; }
  done; }
slot(){ while :; do
    left=$(( $(mins_left) - 15 )); [ $left -lt 20 ] && break
    i=$(claim); w=0; while [ -z "$i" ] && [ $w -lt 20 ]; do sleep 60; w=$((w+1)); i=$(claim); done
    [ -z "$i" ] && { echo "slot $1: no free shards after 20 min"; break; }
    mkdir -p n10p/s$i; echo "slot $1: shard $i/$K, stop-after $left min, $(date)"
    OMP_NUM_THREADS=$T OMP_STACKSIZE=64M ./tlenum_cpu --snapshot level9.snap --index --prune \
      --shard $i/$K --stop-after $left --out n10p/s$i >> logs/s$i.log 2>&1; rc=$?
    grep -q "shard $i/$K complete" logs/s$i.log && touch n10p/s$i/DONE
    rm -rf locks/s$i
    [ $rc -ne 0 ] && { echo "slot $1: shard $i exited with $rc, see logs/s$i.log"; break; }
  done; }
echo "job $SLURM_JOB_ID on $(hostname): $P x $T threads, $(date)"
for p in $(seq 1 $P); do slot $p & sleep 2; done
wait; echo "job $SLURM_JOB_ID finished $(date)"

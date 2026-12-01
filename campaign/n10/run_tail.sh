#!/bin/bash
#SBATCH -p htc -N 1 -c 128 --mem=300G -t 4:00:00 -o logs/tjob_%j.out
# n=10 tail: each unfinished main shard i/64 is split into tail shards j/256 (j = i, i+64, i+128, i+192);
# batches already in n10p/s<i>/progress.tsv are skipped (--also-done). P processes x T threads per node.
P=${P:-8}; T=${T:-16}; K=${K:-64}; KT=${KT:-256}; INPUT=${INPUT:---snapshot level9.snap}; EXTRA=${EXTRA:-}
cd ${WORKDIR:-/scratch/tlingego/tlf-enum}
mkdir -p n10q locks logs
mins_left(){ local t=$(squeue -h -j $SLURM_JOB_ID -o %L) d=0 a b c
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r a b c <<<"$t"; [ -z "$c" ] && { c=$b; b=$a; a=0; }
  echo $(( d*1440 + 10#$a*60 + 10#$b )); }
take(){ mkdir locks/t$1 2>/dev/null && echo $SLURM_JOB_ID > locks/t$1/job; }
claim(){ for j in $(cat tail_list.txt); do
    [ -e n10q/t$j/DONE ] && continue
    if take $j; then echo $j; return; fi
    jid=$(cat locks/t$j/job 2>/dev/null); [ -z "$jid" ] && continue
    st=$(sacct -n -X -j $jid -o State 2>/dev/null | awk '{print $1}' | head -1)
    case "$st" in ""|RUNNING|PENDING|REQUEUED|RESIZING|SUSPENDED) continue;; esac
    mv locks/t$j locks/stale.t$j.$$ 2>/dev/null && rm -rf locks/stale.t$j.$$ && take $j && { echo $j; return; }
  done; }
slot(){ while :; do
    left=$(( $(mins_left) - 15 )); [ $left -lt 20 ] && break
    j=$(claim); w=0; while [ -z "$j" ] && [ $w -lt 20 ]; do sleep 60; w=$((w+1)); j=$(claim); done
    [ -z "$j" ] && { echo "slot $1: no free tail shards after 20 min"; break; }
    i=$((j % K)); mkdir -p n10q/t$j; echo "slot $1: tail shard $j/$KT (main shard s$i), stop-after $left min, $(date)"
    tmp=$(mktemp)
    OMP_NUM_THREADS=$T OMP_STACKSIZE=64M ./tlenum_tail $INPUT --index --prune $EXTRA --shard $j/$KT \
      --also-done n10p/s$i/progress.tsv --stop-after $left --out n10q/t$j > $tmp 2>&1; rc=$?
    cat $tmp >> logs/t$j.log
    [ $rc -eq 0 ] && ! grep -q "stopping cleanly" $tmp && touch n10q/t$j/DONE
    rm -f $tmp; rm -rf locks/t$j
    [ $rc -ne 0 ] && { echo "slot $1: tail shard $j exited with $rc, see logs/t$j.log"; break; }
  done; }
echo "tail job $SLURM_JOB_ID on $(hostname): $P x $T threads, $(date)"
for p in $(seq 1 $P); do slot $p & sleep 2; done
wait; echo "tail job $SLURM_JOB_ID finished $(date)"

#!/bin/bash
# progress of the main shards (n10p); the tail shards are counted by n10final.py
cd /scratch/tlingego/tlf-enum; K=64; D=0; N=0; known=0; fin=0; run=0
for i in $(seq 0 $((K-1))); do
  n=$(grep -m1 -o "shard $i/$K: [0-9]* batches" logs/s$i.log 2>/dev/null | awk '{print $3}')
  d=$(grep -vc '^#' n10p/s$i/progress.tsv 2>/dev/null); d=${d:-0}
  [ -n "$n" ] && { N=$((N+n)); known=$((known+1)); }; D=$((D+d))
  [ -e n10p/s$i/DONE ] && fin=$((fin+1)); [ -d locks/s$i ] && run=$((run+1))
done
[ $known -gt 0 ] && N=$(( N * K / known ))
echo "batches done: $D of ~$N ($(awk "BEGIN{printf \"%.2f\", 100*$D/($N>0?$N:1)}")%)  shards: $fin done, $run running, $((K-fin-run)) waiting"

#!/bin/bash
# Per-shard progress of the n = 10 recount: items done / items in the shard.
# Shard sizes come from each shard's latest log line "shard s/64: N items, M to do".
cd ~/recount
tot=0; done_=0; open=""
for s in $(seq 0 63); do
  n=$(grep -h "^shard $s/64:" logs/n10p_*_$s.out 2>/dev/null | tail -1 | awk '{print $3}')
  d=$(grep -v '^#' out/n10p/progress_$s.tsv 2>/dev/null | wc -l)
  [ -z "$n" ] && { open="$open $s(not started)"; continue; }
  tot=$((tot + n)); done_=$((done_ + d))
  [ "$d" -lt "$n" ] && open="$open $s($((n - d)) left)"
done
echo "items done: $done_ of $tot"
echo "shards not finished:${open:- none}"

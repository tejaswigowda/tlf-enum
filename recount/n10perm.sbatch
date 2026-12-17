#!/bin/bash
#SBATCH -J rc-n10p
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=256G
#SBATCH -t 0-04:00
#SBATCH --array=0-63
#SBATCH -o logs/n10p_%A_%a.out
# n = 10 recount with the A109455 counter, 64 shards (items g with g % 64 == shard).  About 12,500 core-hours in all,
# so each shard needs roughly 4 h on 48 cores: expect 2-3 rounds.
# Resumable: resubmit (all shards, or e.g. --array=5,17) until every shard reports "0 to do".
export PATH=$HOME/.conda/envs/recount/bin:$PATH
cd "$SLURM_SUBMIT_DIR"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
./recount run --lm lv/level9.tlv --lm1 lv/level8.tlv --lm2 lv/level7.tlv --out out/n10p --shard $SLURM_ARRAY_TASK_ID --shards 64

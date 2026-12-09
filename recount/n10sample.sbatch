#!/bin/bash
#SBATCH -J rc-n10s
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=256G
#SBATCH -t 0-04:00
#SBATCH -o logs/n10s_%j.out
# n = 10 cost sample: every item g with g % 10000 == 0 (about 273 of 2.73 million items).
# Resumable: resubmit to continue.  The total cost of n = 10 is about 10,000 x the summed item time.
export PATH=$HOME/.conda/envs/recount/bin:$PATH
cd "$SLURM_SUBMIT_DIR"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
/usr/bin/time -v ./recount run --lm lv/level9.tlv --lm1 lv/level8.tlv --lm2 lv/level7.tlv --out out/n10s --shard 0 --shards 10000

# The n = 10 campaign (ASU Sol, 30 Nov – 1 Dec 2026)

These are the scripts exactly as they ran on Sol's 128-core AMD EPYC 9534 CPU nodes, from the
campaign directory `/scratch/tlingego/tlf-enum` (edit that path to rerun elsewhere). Every node
loads the level-9 snapshot (`level9.snap`, 226 GB, built once with `tlenum_cpu --save-snapshot`)
into memory and shares it between processes.

| file | role |
|---|---|
| `run_prune.sh` | main campaign: the A-range is split into 64 interleaved shards (`--shard i/64`); each Slurm job runs P processes × T threads (8 × 16 per whole node), and each process claims a free shard through a lock directory, resumes it from `n10p/s<i>/progress.tsv`, and stops cleanly before the booking ends |
| `n10status.sh` | progress of the main shards |
| `tail_setup.sh`, `run_tail.sh` | the tail: each unfinished main shard i is split four ways (`--shard j/256`, j ≡ i mod 64); `--also-done n10p/s<i>/progress.tsv` skips batches the main shard already finished. Batches computed by both are compared at the merge |
| `n10final.py` | merges main and tail shards, checks that every batch is present exactly once (or twice with identical results), `hard` = `verify_fail` = 0, and that the self-dual total equals A000609(9) |
| `run_n10.sh`, `merge_shards.py`, `status_n10.py` | the earlier GPU (certificate-wave) campaign, kept as an independent cross-check |

Command per process (main): `tlenum_cpu --snapshot level9.snap --index --prune --shard i/64 --out n10p/s<i>`.
Batches are 1,024 consecutive parents A; shard i holds batches b with b mod 64 = i.

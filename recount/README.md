# recount: an independent recount of A000609(10)

`recount.cpp` counts the threshold functions of n variables a second way, sharing no code with
`tlenum`. Run on ASU Sol in December 2026, it reproduces

**A000609(10) = 4,728,660,917,276,019,846,718**

exactly, with every candidate pair settled by an exactly verified answer.

## Why it is independent

`tlenum` builds each canonical threshold function F of n variables from its two cofactors on the
**weakest** variable. `recount` builds F from its cofactors on the **strongest** variable z:

    F(z, y) = z ? A(y) : B(y),   A, B in level n-1,   B|y0=1 <= A|y0=0,

and F is threshold exactly when A and B have a common weight vector. Every F arises from exactly one
pair (A, B). The two methods therefore test different pairs: at n = 9, 11.0 billion for tlenum against
45.4 billion here. A bug that drops or doubles functions in one search does not repeat in the other.

Nothing is shared but the stored lower levels (input data, re-checked from scratch, below) and the
theorem that the split is correct. The recount has its own

- pair index (halves on y0 and down-sets of level n-2, instead of tlenum's trie),
- accept stages, and a small dense simplex whose answers are all checked exactly, with GLPK's exact
  rational simplex (`glp_exact`) as the fallback (tlenum has its own floating-point simplex),
- certificate cache and pruning: Farkas certificates on partly known functions reject a whole group of
  A against a bucket of B, or one A against a bucket, in one step,
- verification: every accepted F is checked against integer weights on its critical points, and every
  rejection carries a Farkas certificate checked in integer arithmetic,
- aggregation: orbit sizes from Chow parameters (for a threshold function two variables are symmetric
  iff their Chow parameters are equal), instead of tlenum's variable swaps.

## Results

| check | result |
|---|---|
| input levels 0–9 re-checked (`recount verify`): realization, order, duplicates, totals | all `INPUT OK`. Level 9: 993,061,484 functions, each checked against its weights, none repeated; total = A000609(9) |
| n = 2 … 8 | all match OEIS, 0 unresolved pairs |
| n = 9 | 993,061,484 canonical; A000609(9) = 144,130,531,453,121,108; self-dual total = A000609(8). 3.8 core-hours |
| **n = 10** | **1,435,237,331,612 canonical; A000609(10) = 4,728,660,917,276,019,846,718; self-dual total = A000609(9). 0 unresolved pairs** |

The n = 10 run also counts directly:

- labelled positive threshold functions = 4,619,241,224,480,839,446 = A002078(10), the term derived from
  A000609(10) in the companion paper;
- NP-classes of self-dual threshold functions = 52,980,624 = A001532(10), W. Lan's 2010 value, published
  without a method and now independently confirmed.

n = 10 run statistics (`merge.py out/n10 10`):

| | count |
|---|---|
| candidate pairs | 3,096,384,175,035,784 |
| rejected with a whole group (one certificate) | 3,065,310,269,942,795 (99.0%) |
| rejected with a whole bucket | 13,036,667,450,090 |
| rejected by a cached certificate | 16,536,025,820,638 |
| exact LPs, accepted / rejected | 970,674,862,218 / 65,974,490,649 |
| group / bucket LPs | 8,921,149,475 / 340,684,008,575 |
| unresolved (`hard`), failed verifications (`vfail`) | 0, 0 |
| CPU time | 54,060,681 core-seconds ≈ 15,000 core-hours (≈ 117 nodes × 128 cores × 1 h) |

The per-item progress files, logs and hashes are in the release `n10-recount`.

## Running it

```bash
mamba create -y -n recount -c conda-forge glpk gxx_linux-64 numpy python=3.11
export PATH=$HOME/.conda/envs/recount/bin:$PATH CONDA_PREFIX=$HOME/.conda/envs/recount
CXX=x86_64-conda-linux-gnu-c++ ./build.sh
```

Levels go in `lv/`: `level0.tlv` from `mklevel0.py`, levels 1–7 from the repository's `level*.npz` with
`prep_level.py`, level 8 as `level8.tlv`. Level 9 can be tlenum's snapshot `level9.snap`, which
`recount` reads directly (symlink it as `lv/level9.tlv`).

| step | job | must print |
|---|---|---|
| re-check inputs | `sbatch inputs.sbatch` | `INPUT OK` for levels 0–9 |
| n = 2 … 8 | `sbatch small.sbatch` | `ALL MATCH` for each n |
| n = 9 | `sbatch n9.sbatch`, then `python3 merge.py out/n9 9` | `ALL MATCH` |
| n = 10 cost sample | `sbatch n10sample.sbatch` | about 10,000 × its total time ≈ the full cost |
| n = 10 | `sbatch n10.sbatch`, resubmit until `./n10status.sh` says `none`, then `python3 merge.py out/n10 10` | `ALL MATCH` |

All jobs can be resumed: finished items are kept and skipped. Peak memory at n = 10 is 158 GB per process.

`recount run` options: `--lm`, `--lm1`, `--lm2` (levels m, m-1, m-2), `--out`, `--shard s --shards S`,
`--items lo hi`, `--threads`, and the tuning knobs `--gmin`, `--bmin`, `--achunk`, which change speed
only, not results.

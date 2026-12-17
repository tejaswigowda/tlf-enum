# tlf-enum: exact enumeration of threshold functions

**A000609(10) = 4,728,660,917,276,019,846,718**: the number of Boolean threshold functions of
10 variables, the first new term of OEIS A000609 since 2006. Paper: [arXiv:2612.02719](https://arxiv.org/abs/2612.02719).
Data: release [`n10-counts`](https://github.com/tejaswigowda/tlf-enum/releases/tag/n10-counts).
Also: **A109455(10) = 1,383,231,257,042,476**, threshold functions of 10 variables up to permutation of the variables ([below](#a10945510-threshold-functions-up-to-permutation-of-the-variables)).

Archived on Zenodo: [`n9-records`](https://doi.org/10.5281/zenodo.25219291), [`n10-counts`](https://doi.org/10.5281/zenodo.25219070),
[`n10-recount`](https://doi.org/10.5281/zenodo.25218885), [`n10-perm`](https://doi.org/10.5281/zenodo.25294779).

## How to cite
T. Gowda, *The Number of Threshold Functions of Ten Variables: Exact Enumeration by Cofactor Recursion and Certificate-Guided Pruning*, arXiv:2612.02719 [cs.DM], 2026. https://arxiv.org/abs/2612.02719

```bibtex
@misc{gowda2026threshold,
  author        = {Tejaswi Gowda},
  title         = {The Number of Threshold Functions of Ten Variables: Exact Enumeration by
                   Cofactor Recursion and Certificate-Guided Pruning},
  year          = {2026},
  eprint        = {2612.02719},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DM},
  doi           = {10.48550/arXiv.2612.02719},
  url           = {https://arxiv.org/abs/2612.02719}
}
```

Exact enumeration of positive (monotone) threshold functions by pair recursion over the cofactor
decomposition F = x·A + B, with every accepted function backed by a verified integer realization
and every rejected candidate backed by an exact certificate. Certificate-guided pruning (`--prune`)
turns each certificate learned for a cofactor A into a condition on B and cuts whole branches of the
pair index; it is what made n = 10 feasible on CPU nodes. CUDA paths exist for the candidate stages.

## Results

| n | canonical functions (one per permutation class) | all threshold functions, OEIS A000609 | status |
|---|---|---|---|
| 8 | 2,730,166 | 17,561,539,552,946 | reproduced, matches OEIS |
| 9 | 993,061,484 | 144,130,531,453,121,108 | both match OEIS (canonical count: A000617, first in Tautenhahn 2008); reproduced independently here |
| 10 | **1,435,237,331,612** | **4,728,660,917,276,019,846,718** | **new** (1 Dec 2026); self-dual subtotal equals A000609(9); **confirmed by an independent recount** (8 Dec 2026, [`recount/`](recount/)) |

n = 9 run: 11,017,931,200 candidate pairs in 1,809 s on one A100 (80 GB) and 48 host threads.
0 unresolved pairs and 0 verification failures.

Two independent checks, both exact:
- the labelled total equals A000609(9);
- the self-dual functions at level 9 total A000609(8) = 17,561,539,552,946.

Summary of the run: [`results/run9_final.txt`](results/run9_final.txt). Per-batch counters: [`results/run9/progress.tsv`](results/run9/progress.tsv).

n = 10 run: 969,787 batches of 1,024 parents on ASU Sol's AMD EPYC 9534 CPU nodes, 30 Nov – 1 Dec 2026,
1,094 process-hours of 16 threads (about 137 node-hours). 0 unresolved pairs and 0 verification failures.
Checks, all exact:
- the self-dual functions at level 10 total A000609(9) = 144,130,531,453,121,108;
- the 8,583 batches computed twice (by a shard and by its tail split) gave identical results;
- the canonical and total counts lie within 0.1% of the pre-run sampling estimates.

Summary: [`results/n10/n10_final.txt`](results/n10/n10_final.txt). Per-batch counts and logs: release
[`n10-counts`](https://github.com/tejaswigowda/tlf-enum/releases/tag/n10-counts).

**Independent recount (8 Dec 2026).** [`recount/`](recount/) counts n = 10 a second way: it splits on the
strongest variable instead of the weakest, so it tests different pairs (3.1 × 10¹⁵ candidates), and it
shares no code with `tlenum` (its own index, pruning, exact LP via GLPK, certificate checks, and orbit
counting from Chow parameters). It reproduces 1,435,237,331,612 canonical functions and
A000609(10) = 4,728,660,917,276,019,846,718 exactly, with 0 unresolved pairs, in about 15,000 core-hours.
It also counts A002078(10) = 4,619,241,224,480,839,446 directly and confirms A001532(10) = 52,980,624
(W. Lan, 2010). Before running, it re-checked the stored levels 0–9 from scratch: every function against
its weights, no duplicates, totals equal to A000617 and A000609. Progress files and logs: release
[`n10-recount`](https://github.com/tejaswigowda/tlf-enum/releases/tag/n10-recount).

### Heuristic coverage (Table 4.1 of the accompanying paper)

Share of canonical functions each LP-free method recognizes:

| n | 2007 unate cascades | chain-shaped trees | 2008 MMLFT rules | all four extensions |
|---|---|---|---|---|
| 7 | 129 | 3,634 | 3,207 | 27,834 (94.75%) |
| 8 | 257 | 26,617 | 19,249 | 1,826,828 (66.91%) |
| 9 | 513 | 213,590 | 116,113 | 244,885,598 (24.66%)* |

\* All 993,061,484 functions. For 11 of them the midpoint candidates exceed 128-bit arithmetic; `resolve_overflow.py` decided those with the unbounded-integer Python reference (5 recognised). The unate-cascade counts are 2ⁿ + 1 at every n, as they must be.

The n = 8 extensions count was corrected from 1,826,917 to 1,826,828: the Python reference computed
one midpoint in floating point (fixed in `mmlft3.py`). See
[`results/column_level8_exact.json`](results/column_level8_exact.json).

## Data

The [`n9-records`](https://github.com/tejaswigowda/tlf-enum/releases/tag/n9-records) release holds
every level-9 function with its integer realization: 993,061,484 records, 17.6 GB compressed,
95.3 GB raw. The raw SHA-256 is `05ea099fc4f2c03e80beae06a6e23285d0aba716786e404ae558fa12049a2a39`.

```bash
# download the release assets into one folder, then:
sha256sum -c SHA256SUMS
cat n9_records.zst.part* | zstd -d --long=27 > n9_records.bin
sha256sum n9_records.bin                     # must equal the hash above
mkdir r && mv n9_records.bin r/records_000000000.bin
python3 records_to_level.py level8.tlv r     # -> level9.tlv (~143 GB), re-verifying every realization
```
Record layout (little-endian, 96 bytes): `uint32 a, uint32 b, int64 T, int64 w[10]`. The function is
F = B ‖ A, where B is the x₉ = 0 half and A the x₉ = 1 half, and a, b are row indices into
`level8.tlv`. Each record satisfies F(x) = 1 exactly when w·x ≥ T.

## Reproducing

```bash
conda env create -f environment.yml && conda activate tlenum
make                                   # tlenum (CUDA, sm_80), tlenum_cpu, heur, pairidx
python3 prep_level.py 8                # level8.npz -> level8.tlv (levels 1-7 are in the repo; see data/ for level 8)
./tlenum --level level8.tlv --counts counts_8.bin --out run9 [--write] [--index]
python3 finalize.py --level level8.tlv --out run9          # totals + OEIS and self-dual checks
./heur --parent level8.tlv --records run9 --out heur9      # heuristic rows from --write records
```
Without a GPU, `tlenum_cpu` runs the identical pipeline (validated n ≤ 8 here). `run_n9.sh` wraps
the build, validation on n = 7 and n = 8, and the n = 9 run. Every run is resumable from its
`progress.tsv`.

## Code

| file | what it does |
|---|---|
| `tlenum.cu`, `tl_core.cuh` | enumerator: GPU stages 1–5, host exact LP, certificate caches, `--write` records, `--index`, `--prune`, `--waves`, `--snapshot`, `--shard`, `--sample-blocks`, `--also-done` |
| `pairidx.cpp` | standalone indexed pair generator (checks itself against the brute-force scan) |
| `heur.cpp` | heuristic rows of Table 4.1 in C++ (checked function by function against the Python reference; n = 9 in 2.2 h on 32 cores) |
| `resolve_overflow.py` | settles the few functions whose midpoint arithmetic exceeds 128 bits, with the Python reference |
| `finalize.py` | totals, exact resolution of any hard pairs, OEIS and self-dual checks |
| `prep_level.py`, `records_to_level.py` | level file conversion; streaming records → `level{n}.tlv` with verification |
| `mmlft.py`, `mmlft3.py`, `column8.py` | Python reference for the 2007/2008 heuristics and the extensions |
| `build_level.py`, `tlenum.py`, `exact2.py` | Python reference enumerator (n ≤ 8) |
| `pack_records.sh`, `upload_release.sh` | packing records into release parts, uploading them |
| `profile_n9.sh` | stage-time profile used to plan n = 10 |
| `a109455.py` | threshold functions up to permutation (OEIS A109455) from a stored level |

## Verifying the data

Everything through n = 9 is published function by function, so the counts can be checked without
trusting this code:

- **each record is threshold**: its integer weights and threshold reproduce its truth table
  (`records_to_level.py` re-verifies every one while it builds `level9.tlv`);
- **no duplicates**: each canonical function appears once;
- **nothing missing**: the labelled total is A000609(9), and the self-dual functions total
  A000609(8), an independent identity.

For n = 10 the functions are counted, not stored (1,435,237,331,612 canonical functions). The
release `n10-counts` holds exact per-batch totals for all 969,787 batches of 1,024 parents; any batch
can be recomputed independently from the public level-9 data, and the self-dual total equals
A000609(9) exactly. A rerun of a fixed 1% sample (every batch with index ≡ 74 mod 100, the residue
chosen from a public seed) on the unpruned GPU path is under way (`campaign/n10/audit_job.sh`,
`audit_compare.py`); its result will be added here.

`a109455.py levelN.tlv` counts threshold functions up to permutation (OEIS A109455) from a stored
level; it reproduces a(5) = 1,720, a(6) = 38,456, a(7) = 2,490,634 and a(8) = 550,112,272. For a(9) and
a(10), see [A109455(10)](#a10945510-threshold-functions-up-to-permutation-of-the-variables) below.

## How n = 10 was computed

The indexed pair generator (`--index`) replaces the all-pairs scan, which would be about 10¹⁸ table
tests at n = 10. Certificate-guided pruning (`--prune`) then visits only a small part of the
remaining candidates: about 1.1 × 10¹³ of roughly 1.9 × 10¹⁴ candidate pairs reach the leaves of the
search. This cut the projected cost from about 4,750 A100-hours (GPU certificate waves) to about
137 CPU node-hours. The run used 64 strided, lock-claimed, resumable shards with eight 16-thread
processes per node sharing one memory-mapped snapshot of level 9 (226 GB), and a four-way tail split
(`--also-done`) for the last fifth of the batches. The scripts are in [`campaign/n10/`](campaign/n10/),
exactly as run on ASU Sol; `n10final.py` merges all shards and runs every check.

## Repository layout

| path | contents |
|---|---|
| top level | enumerator (`tlenum.cu`, `tl_core.cuh`), heuristics (`heur.cpp`), Python reference, data tools |
| `campaign/n10/` | the n = 10 campaign scripts, exactly as run on ASU Sol (`run_prune.sh`, `run_tail.sh`, `tail_setup.sh`, `n10final.py`), and the 1% audit (`audit_job.sh`, `audit_compare.py`) |
| `family.py` | the OEIS threshold-function family (A000615, A000619, A001529, A001530, A002077–A002080, A116986) computed from A000609, A000617 and A001532, with every relation checked against the published terms |
| `recount/` | the independent recount (strongest-variable split, `recount.cpp`), its Slurm jobs and merge script |
| `results/` | results: `n10/` (final summary and checksums of the n = 10 run), column JSONs, `run9/` per-batch counters, validation runs `val6/`, `val7/` |
| `logs/` | build, validation and run logs |
| `data/` | checksums and reassembly script for the level-8 release |
| `legacy/` | the first GPU pair-filter prototype (`pairs.cu`) and its helpers; superseded by `tlenum` |
| `level1.npz` … `level7.npz` | levels 1–7 with integer realizations (levels 8 and 9 are release assets) |


## A109455(10): threshold functions up to permutation of the variables

A109455(10) = 1,383,231,257,042,476.

A109455(n) counts threshold functions of n variables up to permutation of the variables. It is computed from the canonical threshold functions (one per class under permuting and complementing inputs): each canonical function f contributes the product of (s + 1) over the blocks of its essential variables, where a block is a set of variables with equal Chow parameter and s is its size. Summed over all canonical functions of n or fewer variables, this gives A109455(n).

The n = 10 value was computed by a full run of the independent recount (`recount/`, commit ce502c9), which also reproduced A000617(10) = 1,435,237,331,612 and A000609(10) = 4,728,660,917,276,019,846,718 exactly. The same formula applied to the released level-9 functions gives A109455(9) = 448,764,716,674, in agreement with J. Guillochon's Burnside computation.

Data: release [n10-perm](https://github.com/tejaswigowda/tlf-enum/releases/tag/n10-perm) (doi:[10.5281/zenodo.25294779](https://doi.org/10.5281/zenodo.25294779)). To reproduce the total, extract `n10-perm-progress.tar.gz` from the release and run `python3 recount/merge.py out/n10p 10`. A proof of the formula is in T. Gowda, "The threshold-function sequences: relations, new terms and independent checks" (submitted).

## License and citation

Code: MIT ([`LICENSE`](LICENSE)). Data (release assets and result files): CC BY 4.0.
Please cite the paper, [arXiv:2612.02719](https://arxiv.org/abs/2612.02719) (see *How to cite* above,
or [`CITATION.cff`](CITATION.cff), which GitHub shows as "Cite this repository").
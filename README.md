# tlf-enum: enumerating threshold logic functions to n = 9 (and toward n = 10)

Exact enumeration of positive (monotone) threshold functions by pair recursion over the cofactor
decomposition F = x·A + B, with every accepted function backed by a verified integer realization
and every rejected candidate backed by an exact certificate. CUDA for the candidate stages, exact
arithmetic on the host.

## Results

| n | canonical functions (one per permutation class) | all threshold functions, OEIS A000609 | status |
|---|---|---|---|
| 8 | 2,730,166 | 17,561,539,552,946 | reproduced, matches OEIS |
| 9 | **993,061,484** | 144,130,531,453,121,108 | **new canonical count**; total matches OEIS |

n = 9 run: 11,017,931,200 candidate pairs in 1,809 s on one A100 (80 GB) and 48 host threads.
0 unresolved pairs and 0 verification failures.

Two independent checks, both exact:
- the labelled total equals A000609(9);
- the self-dual functions at level 9 total A000609(8) = 17,561,539,552,946.

Summary of the run: [`run9_final.txt`](run9_final.txt). Per-batch counters: [`run9/progress.tsv`](run9/progress.tsv).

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
| `tlenum.cu`, `tl_core.cuh` | enumerator: GPU stages 1–5, host exact LP, certificate caches, `--write` records, `--index`, `--pool` |
| `pairidx.cpp` | standalone indexed pair generator (checks itself against the brute-force scan) |
| `heur.cpp` | heuristic rows of Table 4.1 in C++ (checked function by function against the Python reference; n = 9 in 2.2 h on 32 cores) |
| `resolve_overflow.py` | settles the few functions whose midpoint arithmetic exceeds 128 bits, with the Python reference |
| `finalize.py` | totals, exact resolution of any hard pairs, OEIS and self-dual checks |
| `prep_level.py`, `records_to_level.py` | level file conversion; streaming records → `level{n}.tlv` with verification |
| `mmlft.py`, `mmlft3.py`, `column8.py` | Python reference for the 2007/2008 heuristics and the extensions |
| `build_level.py`, `tlenum.py`, `exact2.py` | Python reference enumerator (n ≤ 8) |
| `pack_records.sh`, `upload_release.sh` | packing records into release parts, uploading them |
| `profile_n9.sh` | stage-time profile used to plan n = 10 |

## Toward n = 10

The indexed pair generator (`--index`) replaces the all-pairs scan, which would be about 10¹⁸ table
tests at n = 10. Its work grows with the pairs found: it reproduces the n = 9 total of
11,017,931,200 pairs, about 190× faster than the scan. The open cost is the exact-LP residual
(5.3% of pairs at n = 9). See the roadmap in the paper.

## License and citation

Code: MIT ([`LICENSE`](LICENSE)). Data (release assets and result files): CC BY 4.0.
Please cite via [`CITATION.cff`](CITATION.cff).

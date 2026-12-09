## Independent recount of A000609(10)

A second computation of the number of threshold functions of ten variables, by different code
(`recount/recount.cpp`) that shares nothing with `tlenum`. It splits each function on its **strongest**
variable, where `tlenum` split on the weakest, so the two searches test different candidate pairs.

| | recount (this release) | tlenum (release `n10-counts`) |
|---|---|---|
| canonical threshold functions of 10 variables | 1,435,237,331,612 | 1,435,237,331,612 |
| A000609(10) | 4,728,660,917,276,019,846,718 | 4,728,660,917,276,019,846,718 |
| self-dual total (= A000609(9)) | 144,130,531,453,121,108 | 144,130,531,453,121,108 |
| candidate pairs | 3.10 × 10¹⁵ | 1.9 × 10¹⁴ |
| unresolved pairs / failed verifications | 0 / 0 | 0 / 0 |
| CPU time | ≈ 15,000 core-hours | ≈ 137 node-hours |

Also counted directly:
- A002078(10) = 4,619,241,224,480,839,446 (labelled positive threshold functions);
- A001532(10) = 52,980,624 (NP-classes of self-dual threshold functions), confirming W. Lan's 2010 value.

Before the run, `recount verify` re-checked every stored input level, 0 to 9, from scratch. Every function
was checked against its integer weights, none was repeated, and the totals equal A000617 and A000609. At
level 9 that covers 993,061,484 functions.

### Assets
- `recount_n10_outputs.tar.gz`: the per-item progress files of the n = 10 and n = 9 runs (`out/n10`,
  `out/n9b`), the Slurm logs of every n = 10 shard, the input-check log, and the exact source and job scripts as run.
- `recount_n10.sha256`: SHA-256 of the archive and of `recount.cpp`.

To re-merge: `tar xzf recount_n10_outputs.tar.gz && python3 merge.py out/n10 10`. It must print `ALL MATCH`.

Run on ASU Sol (Research Computing, Arizona State University), 7–8 December 2026.

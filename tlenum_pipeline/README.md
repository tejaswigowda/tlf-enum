# tlenum: C++/CUDA pair-recursion enumerator (n = 9 run)

Counts canonical positive threshold functions level by level and checks the totals against OEIS
A000609 and the self-dual checksum (the self-dual functions at level n must total A000609(n − 1)).

## Validated so far (CPU build, on a 2-core machine)
- n = 2 … 8: every count matches OEIS and the self-dual checksum; zero hard pairs, zero verification failures.
- n = 8 from level 7 in 53 s on 2 cores (Python: 50 min).
- 9-variable path: identical counts to the Python reference on two A-blocks (one with 11,851 certificate and 310 LP rejections).
- GPU kernels compile for sm_80 with NVRTC/ptxas (no spills); the host CUDA code is first compiled on your machine.

## Run (in ~/tlf-enum, next to level6/7/8.npz and counts_8.bin)
```
tar xzf tlenum_pipeline.tar.gz
conda activate tlenum
nohup ./run_n9.sh > n9.out 2>&1 &
tail -f n9.out
```
The script builds both binaries, converts the levels, validates the GPU build on n = 7 and n = 8 (must print MATCH),
then runs n = 9 with one progress line per batch. It is **resumable**: run it again to continue after an interruption.

Options (environment variables):
- `WRITE=1` stores level 9 (records, ~96 bytes per function, roughly 130 GB at ~1.4 × 10⁹ functions). Leave off for count-only.
- `RANGE="0 1365083"` processes part of the A side (e.g. half per session); later sessions use the other half with a separate `--out`, or the same settings to resume.
- `THREADS=32` OpenMP threads (defaults to all cores). Do not leave `OMP_NUM_THREADS=1` exported.

## Expected
- validation: seconds.
- n = 9: ~344 batches of ≤32M pairs. CPU-only projection ~3–4 h on 32 cores; the GPU stages should cut this substantially.
- end: `A000609(9) check … MATCH` and `self-dual check … MATCH`; then `finalize.py` resolves any hard pairs exactly and prints the final totals.

## If the GPU build fails to compile or validate
`./tlenum_cpu --level level8.tlv --counts counts_8.bin --out run9cpu` runs the identical pipeline on the CPU.

## Files
- `tlenum.cu`, `tl_core.cuh`: pipeline (GPU stages 1–5, host exact LP, shared + per-A certificate caches, checkpoints)
- `prep_level.py`: level{m}.npz → level{m}.tlv
- `records_to_level.py`: `--write` records → level{m+1}.tlv (verifies every realization)
- `finalize.py`: totals, exact resolution of hard pairs, OEIS and self-dual checks

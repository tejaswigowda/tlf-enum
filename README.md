# A100 session kit: level 8, exact n = 9 pair count, n = 8 column

## Run

```
tar xzf tl_a100_kit.tar.gz && cd kit
pip install numpy scipy            # if missing
bash run_all.sh                    # everything, ~1–2 h depending on core count
```

Then send back `results.tar.gz`.

Steps are skipped if their outputs already exist, so you can re-run after an interruption. Override sizes with environment variables:

```
PROCS=32 SAMPLES=5000 EXT_SAMPLE=50000 bash run_all.sh
```

## What each step does and what to expect

| step | output | expected | time |
| --- | --- | --- | --- |
| 1. build levels 1–8 | `level8.npz` (2,730,166 functions, each with integer weights) | prints MATCH for every n, ending with A000609(8) = 17,561,539,552,946 | ~100 core-min ÷ cores |
| 2. GPU pair counter | `counts_8.bin`, `results/pairs8.txt` | level-7 check must print 7,087,744; then the **exact n = 9 candidate-pair count** | seconds to minutes |
| 3. n = 9 sample | `results/sample_level8.json` | stage shares, LP rate, projected n = 9 cost and canonical count | minutes |
| 4. n = 8 column | `results/column_level8.json` | cascades = 257 exactly; chain-shaped and 2008 rules exhaustive; extensions ±0.3 pp | ~2–3 core-h ÷ cores |

If step 1 prints MISMATCH, or step 2 does not print 7,087,744 for level 7, the script stops. Send me the logs.

## No nvcc?

The script falls back to `pairs_cupy.py`, which needs `pip install cupy-cuda12x`. That build works with CUDA 13 drivers.

## Already have your own level-8 data?

Skip step 1 by writing `level8.npz` with arrays `tabs` (packed truth tables, `uint8[k, 32]`, little-endian bit order, bit p = point p with bit i of p = variable i, variables ordered strongest first), `W` (`int64[k, 8]`), `T` (`int64[k]`) and `m = 8`. Steps 3–4 need the weights; step 2 needs only the tables.

## Files

- `build_level.py`: level builder (pair recursion, parallel last level, verified counts)
- `tlenum.py`, `exact2.py`: enumerator and exact layer (from the paper)
- `prep_pairs.py`, `pairs.cu`, `pairs_cupy.py`: GPU bit filter for the next level's candidate pairs
- `pairs_cpu_ref.py`: CPU reference for the same file (validation on small levels)
- `sample9.py`: n = 9 stage rates from sampled A's
- `column8.py`, `mmlft.py`, `mmlft3.py`: Table 4.1 rows

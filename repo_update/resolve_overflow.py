"""Resolve the functions that heur skipped because of 128-bit overflow, with the exact Python reference.
1. finds the chunks of OUT/progress.tsv with overflow > 0
2. reruns ./heur on just those chunks with --dump to get the function indices
3. rebuilds each function from the records and runs mmlft3.recognise (unbounded integers, exact fractions)
usage: python3 resolve_overflow.py level8.tlv run9w heur9      (run from the folder with heur, mmlft.py, mmlft3.py)
"""
import sys, os, glob, subprocess, numpy as np
from mmlft3 import Opt, recognise
from fractions import Fraction
import mmlft3
src = open(mmlft3.__file__).read()
assert "Fraction(Wb[v] * ss, sb)" in src, "mmlft3.py is the old float version; use the one from the repo"

parent, rundir, out = sys.argv[1:4]
REC = np.dtype([("a", "<u4"), ("b", "<u4"), ("T", "<i8"), ("w", "<i8", (10,))])
with open(parent, "rb") as f:
    assert f.read(4) == b"TLV1"; m, Wl = (int(x) for x in np.fromfile(f, "<i4", 2)); k = int(np.fromfile(f, "<i8", 1)[0])
    tabs = np.fromfile(f, "<u8", k * Wl).reshape(k, Wl)
nv = m + 1
files = sorted(glob.glob(f"{rundir}/records_*.bin")) if os.path.isdir(rundir) else [rundir]
starts, tot = [], 0
for fn in files: starts.append(tot); tot += os.path.getsize(fn) // REC.itemsize

def record(i):
    j = max(x for x in range(len(files)) if starts[x] <= i)
    return np.fromfile(files[j], dtype=REC, count=1, offset=(i - starts[j]) * REC.itemsize)[0]

chunks = []
for line in open(f"{out}/progress.tsv"):
    if line.startswith("#") or not line.strip(): continue
    v = line.split("\t")
    if int(v[8]) > 0: chunks.append((int(v[0]), int(v[1]), int(v[8])))
print(f"{sum(c[2] for c in chunks)} overflow functions in {len(chunks)} chunks")
idx = []
for c0, c1, n in chunks:
    d = f"ovf_{c0}"
    subprocess.run(["rm", "-rf", d]); subprocess.run(["./heur", "--parent", parent, "--records", rundir, "--out", d,
                    "--range", str(c0), str(c1), "--rows", "ext", "--dump", d + ".flags"], check=True, stdout=subprocess.DEVNULL)
    fl = [int(x) for x in open(d + ".flags")]
    got = [c0 + i for i, f in enumerate(fl) if f & 64]
    assert len(got) == n, (c0, len(got), n)
    idx += got
ext = Opt(scale=True, generous=True, ties=True, segment=True, beam=4, chow=True)
acc = 0
for i in idx:
    r = record(i); A, B = int(r["a"]), int(r["b"])
    t = int.from_bytes(tabs[B].tobytes(), "little") | (int.from_bytes(tabs[A].tobytes(), "little") << (1 << m))
    e = recognise(t, nv, ext); acc += bool(e)
    print(f"  function {i}: F = x*A{A} + B{B}  ->  {'recognised' if e else 'not recognised'}", flush=True)
print(f"\noverflow functions recognised by all four extensions: {acc} of {len(idx)}")

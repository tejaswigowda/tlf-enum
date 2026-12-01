"""CPU reference for pairs.cu, reading the same input file (slow; for validation on small levels)."""
import sys, numpy as np, time
f = open(sys.argv[1], "rb")
m, W = np.fromfile(f, "<i4", 2); k = int(np.fromfile(f, "<i8", 1)[0])
tabs = np.fromfile(f, "<u8", k * W).reshape(k, W); req = np.fromfile(f, "<u8", k * W).reshape(k, W)
t0 = time.time(); total = 0; counts = np.zeros(k, dtype='<u8')
for a in range(k):
    nA = ~tabs[a]; R = req[a]
    ok = np.all((tabs & nA) == 0, axis=1) & np.all((tabs & R) == R, axis=1)
    counts[a] = int(ok.sum()); total += int(counts[a])
print(f"CPU reference: candidate pairs for level {m+1}: {total}  ({time.time()-t0:.0f}s)")
if len(sys.argv) > 2: counts.tofile(sys.argv[2])

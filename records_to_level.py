"""Turn tlenum --write records (from level m) into level{m+1}.tlv, streaming one batch file at a time.

record layout (little-endian, 96 bytes): uint32 a, uint32 b, int64 T, int64 w[10]
F = B (x_m = 0 half) || A (x_m = 1 half), with A, B taken from the parent level.
Every realization is verified on all 2^(m+1) points before it is written.
Memory: the parent level plus one batch file (a few GB at level 8 -> 9).
Disk: about 144 bytes per function for level{m+1}.tlv (~143 GB at n = 9), plus the same again temporarily.
usage: python3 records_to_level.py level8.tlv run9w   -> level9.tlv
"""
import sys, os, glob, shutil, numpy as np

REC = np.dtype([("a", "<u4"), ("b", "<u4"), ("T", "<i8"), ("w", "<i8", (10,))])

def load_tlv_tables(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"TLV1"
        m, Wl = (int(x) for x in np.fromfile(f, "<i4", 2)); k = int(np.fromfile(f, "<i8", 1)[0])
        tabs = np.fromfile(f, "<u8", k * Wl).reshape(k, Wl)
    return m, tabs

def main(parent, rundir):
    m, tabs = load_tlv_tables(parent)
    N = 1 << m; nv = m + 1; NF = 1 << nv; Wf = max(1, NF // 64)
    bits = np.unpackbits(tabs.view(np.uint8), axis=1, bitorder="little")[:, :N].astype(bool)
    pts = ((np.arange(NF)[:, None] >> np.arange(nv)[None, :]) & 1).astype(np.int64)
    files = sorted(glob.glob(f"{rundir}/records_*.bin"))
    total = sum(os.path.getsize(f) // REC.itemsize for f in files)
    out = f"level{nv}.tlv"; tmp_t, tmp_w, tmp_T = out + ".tabs", out + ".w", out + ".T"
    ft, fw, fT = open(tmp_t, "wb"), open(tmp_w, "wb"), open(tmp_T, "wb")
    done = 0; wmax = 0
    for fn in files:
        R = np.fromfile(fn, dtype=REC)
        for c0 in range(0, len(R), 500000):
            r = R[c0:c0 + 500000]
            F = np.concatenate([bits[r["b"]], bits[r["a"]]], axis=1)
            W = r["w"][:, :nv]; T = r["T"]
            S = W @ pts.T
            ok = ((S >= T[:, None]) == F).all(1)
            if not ok.all(): sys.exit(f"{int((~ok).sum())} records in {fn} fail verification")
            pad = Wf * 64 - NF
            Fb = F if not pad else np.concatenate([F, np.zeros((len(F), pad), bool)], axis=1)
            np.packbits(Fb, axis=1, bitorder="little").view("<u8").tofile(ft)
            W.astype("<i8").tofile(fw); T.astype("<i8").tofile(fT)
            done += len(r); wmax = max(wmax, int(W.max()) if len(r) else 0)
        print(f"  {os.path.basename(fn)}: {done:,}/{total:,} verified", flush=True)
    for f in (ft, fw, fT): f.close()
    with open(out, "wb") as f:
        f.write(b"TLV1"); np.array([nv, Wf], "<i4").tofile(f); np.array([total], "<i8").tofile(f)
        for t in (tmp_t, tmp_w, tmp_T):
            with open(t, "rb") as src: shutil.copyfileobj(src, f, 64 << 20)
            os.remove(t)
    print(f"{out}: {total:,} functions on {nv} variables, all realizations verified; max weight {wmax}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

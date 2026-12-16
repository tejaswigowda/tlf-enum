"""Sum recount progress files and check against OEIS.  usage: python3 merge.py OUTDIR m_plus_1"""
import sys, glob
A609 = [2, 4, 14, 104, 1882, 94572, 15028134, 8378070864, 17561539552946, 144130531453121108, 4728660917276019846718]
A455 = [2, 4, 10, 34, 178, 1720, 38456, 2490634, 550112272, 448764716674]
A617 = [2, 3, 5, 10, 27, 119, 1113, 29375, 2730166, 993061484, 1435237331612]
d, n = sys.argv[1], int(sys.argv[2])
tot = {}; items = set(); dup = 0; hard = 0
for fn in sorted(glob.glob(f"{d}/progress_*.tsv")):
    hdr = None
    for line in open(fn):
        f = line.rstrip("\n").split("\t")
        if line.startswith("#"): hdr = [h.lstrip("#") for h in f]; continue
        if f[0] in items: dup += 1; continue
        items.add(f[0])
        for h, v in zip(hdr[1:], f[1:]): tot[h] = tot.get(h, 0) + (float(v) if h == "sec" else int(v))
for fn in glob.glob(f"{d}/hard_*.tsv"): hard += sum(1 for _ in open(fn))
print(f"items {len(items)}  duplicate lines {dup}  hard pairs listed {hard}")
print("  ".join(f"{k} {v:,}" if k != "sec" else f"{k} {v:,.0f}" for k, v in tot.items()))
chk = [("canonical", tot.get("canon"), A617[n]), ("all threshold (A000609)", tot.get("all"), A609[n]), ("self-dual all = A000609(n-1)", tot.get("sd_all"), A609[n - 1])]
if "perm" in tot and n < len(A455): chk.append(("permutation classes (A109455)", tot["perm"], A455[n]))
elif "perm" in tot: print(f"permutation classes A109455({n}) = {tot['perm']:,}  (no published value)")
ok = True
for name, got, want in chk:
    print(f"{name}: {got:,}  expected {want:,}  {'MATCH' if got == want else 'MISMATCH'}"); ok &= got == want
print("ALL MATCH" if ok and not hard and not tot.get("hard") else "NOT CONFIRMED")

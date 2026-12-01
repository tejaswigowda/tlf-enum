#!/bin/bash
# one-time switch from the main campaign to the tail. Run on the login node in the campaign directory.
set -e
cd ${WORKDIR:-/scratch/tlingego/tlf-enum}
K=${K:-64}
echo "1. cancelling PENDING main-campaign jobs (running ones keep going until their bookings end)"
[ -z "$NOCANCEL" ] && { scancel -u $USER -n run_prune.sh -t PENDING || true; }
echo "2. checking for half-written lines (report only; running processes are still appending)"
python3 - <<'PY'
import glob
n = 0
for f in glob.glob('n10p/s*/progress.tsv'):
    L = [l for l in open(f).read().split('\n') if l]
    out = [l for l in L if l.startswith('#') or len(l.split('\t')) == 19]
    if len(out) != len(L): n += len(L) - len(out); print('  half-written line(s) in', f, len(L) - len(out))
print('  half-written lines found:', n, '(0 expected)')
PY
echo "3. building the tail list"
K=$K python3 - <<'PY'
import re, glob, os
K = int(os.environ['K']); exp = {}; have = {}
for lg in glob.glob('logs/s*.log'):
    for m in re.finditer(r'shard (\d+)/(\d+): (\d+) batches', open(lg, errors='replace').read()):
        if int(m.group(2)) == K: exp[int(m.group(1))] = int(m.group(3))
for i in range(K):
    try: have[i] = sum(1 for l in open(f'n10p/s{i}/progress.tsv') if l.strip() and not l.startswith('#'))
    except FileNotFoundError: have[i] = 0
left = sorted(((exp.get(i, 0) - have[i]), i) for i in range(K) if exp.get(i, 0) - have[i] > 0)[::-1]
js = []
for n, i in left: js += [i + r * K for r in range(4)]
open('tail_list.txt', 'w').write(' '.join(map(str, js)) + '\n')
print(f'  {len(left)} unfinished main shards, {sum(n for n, _ in left):,} batches left -> {len(js)} tail shards; most left: ' +
      ', '.join(f's{i} {n}' for n, i in left[:5]))
PY
echo "4. building tlenum_tail (tlenum + --also-done)"
cp tlenum.cu tlenum_tail.cu
python3 - <<'PY'
s = open('tlenum_tail.cu').read()
if '--also-done' not in s:
    a = 'std::string parentp, recordsp, snapin, snapout;'; assert s.count(a) == 1
    s = s.replace(a, 'std::vector<std::string> also_done; ' + a)
    b = '    else if (s == "--out") outdir = argv[++i];'; assert s.count(b) == 1
    s = s.replace(b, '    else if (s == "--also-done") also_done.push_back(argv[++i]);\n' + b)
    c = "      if (line.empty() || line[0] == '#') continue; done.insert((u32)std::stoul(line)); } }"; assert s.count(c) == 1
    s = s.replace(c, c + """
  for (auto& ap : also_done) { std::ifstream in2(ap); std::string l2; size_t n0 = done.size();
    while (std::getline(in2, l2)) { if (l2.empty() || l2[0] == '#') continue; done.insert((u32)std::stoul(l2)); }
    printf("also-done %s: %zu batches\\n", ap.c_str(), done.size() - n0); }""")
    open('tlenum_tail.cu', 'w').write(s)
print('  patched')
PY
g++ -O3 -g -march=native -fopenmp -std=c++17 -x c++ -o tlenum_tail tlenum_tail.cu
echo "  built tlenum_tail"
chmod +x run_tail.sh
echo "ready: submit run_tail.sh jobs"

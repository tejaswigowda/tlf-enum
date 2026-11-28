#!/usr/bin/env bash
# P4 measurement: where the n = 9 time goes, and what the enablers buy. About 15 minutes on the A100 node.
# Three settings on the same two slices of level 8 (A = 0..60000 and A = 2,000,000..2,040,000):
#   base   - the published run9 settings (scan filter, no pool)
#   pool   - per-A pool of m-variable directions before the LP
#   index  - pool + indexed pair generation on the host instead of the GPU scan
# Every setting must give the same pairs and canon counts; only the stage counts and times may differ.
set -euo pipefail
export OMP_NUM_THREADS=${THREADS:-$(getconf _NPROCESSORS_ONLN)}
make ${BIN:-tlenum} >/dev/null
for cfg in base pool index; do
  case $cfg in base) opt="--pool 0";; pool) opt="--pool 16";; index) opt="--pool 16 --index";; esac
  if [ -n "${SMALL:-}" ]; then slices=("0 300" "2000000 2000040"); else slices=("0 60000" "2000000 2040000"); fi
  for r in "${slices[@]}"; do
    d=prof_${cfg}_${r%% *}; rm -rf "$d"
    ./${BIN:-tlenum} --level level8.tlv --counts counts_8.bin --out "$d" --range $r $opt > "$d.log" 2>&1
  done
done
echo "setting  slice      pairs          canon      lp_yes   lp_no    pool    wall_s   stage1-5_s  stage6_s  cert_ts  lp_ts"
for f in prof_*.log; do
  awk -v n="${f%.log}" '/^batch/ {
      for (i = 1; i <= NF; i++) { if ($i == "pairs") p += $(i+1); if ($i == "canon") c += $(i+1); if ($i == "pool") q += $(i+1);
        if ($i == "lp") { split($(i+1), x, "/"); y += x[1]; z += x[2] } }
      match($0, /  [0-9.]+s \[/); w += substr($0, RSTART + 2, RLENGTH - 5)
      match($0, /stages 1-5 [0-9.]+/); s15 += substr($0, RSTART + 11, RLENGTH - 11)
      match($0, /stage 6 [0-9.]+/); s6 += substr($0, RSTART + 8, RLENGTH - 8)
      match($0, /cert [0-9.]+ pool/); ct += substr($0, RSTART + 5, RLENGTH - 10)
      match($0, /lp [0-9.]+\]/); lt += substr($0, RSTART + 3, RLENGTH - 4) }
    /pair index built/ { ib = $5 }
    END { split(n, a, "_"); printf "%-8s %-10s %-14d %-10d %-8d %-8d %-7d %-8.1f %-11.1f %-9.1f %-8.0f %-6.0f %s\n",
          a[2], a[3], p, c, y, z, q, w, s15, s6, ct, lt, ib ? "(index build " ib ")" : "" }' "$f"
done | sort -k2,2 -k1,1

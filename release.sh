#!/usr/bin/env bash
# Upload data/*.part-*, SHA256SUMS and reassemble.sh as release "data-level8" of tejaswigowda/tlf-enum.
set -euo pipefail
cd "$(dirname "$0")"
OWNER=tejaswigowda
REPO=tlf-enum
TAG=data-level8
NAME="Level 8 data and n=9 pair counts"
BODY="2,730,166 canonical threshold functions of 8 variables with integer realizations; per-A n=9 candidate-pair counts (total 11,017,931,200). Verify with SHA256SUMS; rebuild with reassemble.sh."

ls data/*.part-* >/dev/null 2>&1 || { echo "no data/*.part-* in $(pwd): run this on the cluster in ~/tlf-enum"; exit 1; }
if [ -z "${GH_TOKEN:-}" ]; then read -r -s -p "GitHub token: " GH_TOKEN; echo; fi
GH_TOKEN=$(printf "%s" "$GH_TOKEN" | tr -cd "A-Za-z0-9_")
AUTH=(-H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28")
API="https://api.github.com/repos/$OWNER/$REPO"
getid() { python3 -c 'import sys,json
try: print(json.load(sys.stdin).get("id",""))
except Exception: print("")'; }

# reuse the release if it exists, otherwise create it
resp=$(curl --http1.1 -sS "${AUTH[@]}" "$API/releases/tags/$TAG")
id=$(printf '%s' "$resp" | getid)
if [ -z "$id" ]; then
  payload=$(python3 -c 'import json,sys; print(json.dumps({"tag_name":sys.argv[1],"name":sys.argv[2],"body":sys.argv[3]}))' "$TAG" "$NAME" "$BODY")
  resp=$(curl --http1.1 -sS -X POST "${AUTH[@]}" "$API/releases" -d "$payload")
  id=$(printf '%s' "$resp" | getid)
fi
[ -n "$id" ] || { echo "GitHub refused: $resp"; exit 1; }
echo "release id $id"

for f in data/*.part-* data/SHA256SUMS data/reassemble.sh; do
  n=$(basename "$f")
  printf '%-28s ' "$n"
  curl --http1.1 -sS -X POST "${AUTH[@]}" -H "Content-Type: application/octet-stream" --data-binary @"$f" \
    "https://uploads.github.com/repos/$OWNER/$REPO/releases/$id/assets?name=$n" \
    | python3 -c 'import sys,json
d=json.load(sys.stdin)
print(d.get("size"), d.get("state") or d.get("message") or d.get("errors"))'
done
echo "done: https://github.com/$OWNER/$REPO/releases/tag/$TAG"

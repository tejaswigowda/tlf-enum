#!/usr/bin/env bash
# Upload every file in a folder as assets of one GitHub release (created if missing). Skips assets already there.
# usage: bash upload_release.sh n9-records dist        (repo defaults to tejaswigowda/tlf-enum)
set -euo pipefail
TAG=${1:?tag}; DIR=${2:?folder}; REPO=${REPO:-tejaswigowda/tlf-enum}
API=https://api.github.com/repos/$REPO; UP=https://uploads.github.com/repos/$REPO
[ -n "${GH_TOKEN:-}" ] || { read -rsp "GitHub token: " GH_TOKEN; echo; }
GH_TOKEN=$(printf %s "$GH_TOKEN" | tr -cd 'A-Za-z0-9_')
H=(-H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" --http1.1 -sS)
json() { python3 -c "import sys,json; d=json.load(sys.stdin); print($1)"; }

rel=$(curl "${H[@]}" "$API/releases/tags/$TAG")
id=$(printf %s "$rel" | json "d.get('id','')")
if [ -z "$id" ]; then
  body=$(cat "$DIR/MANIFEST.txt" 2>/dev/null || echo "$TAG")
  rel=$(python3 -c "import json,sys; print(json.dumps({'tag_name':sys.argv[1],'name':sys.argv[1],'body':sys.argv[2]}))" "$TAG" "$body" \
        | curl "${H[@]}" -X POST "$API/releases" -d @-)
  id=$(printf %s "$rel" | json "d.get('id','')")
  [ -n "$id" ] || { echo "could not create release:"; echo "$rel" | head -20; exit 1; }
  echo "created release $TAG (id $id)"
fi
have=$(curl "${H[@]}" "$API/releases/$id/assets?per_page=100" | json "' '.join(a['name'] for a in d)")
for f in "$DIR"/*; do
  n=$(basename "$f")
  if [[ " $have " == *" $n "* ]]; then echo "skip $n (already uploaded)"; continue; fi
  for try in 1 2 3; do
    echo "upload $n ($(du -h "$f" | cut -f1)), try $try"
    out=$(curl "${H[@]}" -X POST -H "Content-Type: application/octet-stream" --data-binary @"$f" \
          "$UP/releases/$id/assets?name=$n") || true
    st=$(printf %s "$out" | json "d.get('state','')" 2>/dev/null || true)
    [ "$st" = uploaded ] && { echo "  ok"; break; }
    echo "  failed: $(printf %s "$out" | head -c 300)"
    # a failed upload can leave a broken asset with this name; delete it before retrying
    aid=$(curl "${H[@]}" "$API/releases/$id/assets?per_page=100" | json "next((str(a['id']) for a in d if a['name']=='$n'),'')")
    [ -n "$aid" ] && curl "${H[@]}" -X DELETE "$API/releases/assets/$aid"
    [ $try = 3 ] && { echo "giving up on $n; rerun the script to resume"; exit 1; }
  done
done
echo "done: https://github.com/$REPO/releases/tag/$TAG"
unset GH_TOKEN

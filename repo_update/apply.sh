#!/usr/bin/env bash
# Apply the repo cleanup: run from the root of your tlf-enum clone, with repo_update/ unpacked next to it.
#   tar xzf repo_update.tar.gz && bash repo_update/apply.sh && git push
set -euo pipefail
U=$(cd "$(dirname "$0")" && pwd)
[ -f tlenum.cu ] && [ -d .git ] || { echo "run this from the root of the tlf-enum clone"; exit 1; }
git pull --ff-only
for f in README.md LICENSE CITATION.cff Makefile tlenum.cu tl_core.cuh heur.cpp pairidx.cpp profile_n9.sh \
         records_to_level.py pack_records.sh upload_release.sh mmlft3.py results/column_level8_exact.json; do
  mkdir -p "$(dirname "$f")"; cp "$U/$f" "$f"
done
git rm -r -q --ignore-unmatch tlenum_writefix            # superseded: its fixes are now in the root files
for p in heur pairidx 'prof_*' 'heur9/' 'dist/' '*.tar.gz' 'core*'; do grep -qxF "$p" .gitignore || echo "$p" >> .gitignore; done
git add -A README.md LICENSE CITATION.cff Makefile tlenum.cu tl_core.cuh heur.cpp pairidx.cpp profile_n9.sh \
          records_to_level.py pack_records.sh upload_release.sh mmlft3.py results/column_level8_exact.json .gitignore
git status --short
git commit -q -m "Publish n = 9 results: README, license, citation; heur.cpp, pairidx.cpp, write fix; exact E3 midpoint in mmlft3.py" \
  && echo "committed; now run: git push"

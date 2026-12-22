#!/usr/bin/env bash
# In the current atlas folder: old addresses -> ATLAS-science (Atlas_Science keeps its own), then rebuild; must give the same files.
set -euo pipefail
git grep -lIi zebozebo702 -- . ':!.github' | tr '\n' '\0' | xargs -0 -r sed -i -E '
s#(github\.com|raw\.githubusercontent\.com)/ZeboZebo702/([A-Za-z0-9_.-]+)#\1/ATLAS-science/\2#gI
s#zebozebo702\.github\.io/([A-Za-z0-9_.-]+)#atlas-science.github.io/\1#gI
s#(github\.com|raw\.githubusercontent\.com)/ATLAS-science/Atlas_Science#\1/ZeboZebo702/Atlas_Science#g
s#atlas-science\.github\.io/Atlas_Science#zebozebo702.github.io/Atlas_Science#g
s#github\.com/ATLAS-science/computer_arithmetic#github.com/ZeboZebo702/computer_arithmetic#g'
git add -A
[ ! -f tools/build_atlas.py ] || python3 tools/build_atlas.py >/dev/null
for a in */data/atlas.yaml; do [ -e "$a" ] || continue; ATLAS_SUB="${a%%/*}" python3 tools/build_atlas.py >/dev/null; done
git diff --exit-code --stat

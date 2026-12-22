#!/usr/bin/env bash
# Moves conference atlas repositories from ZeboZebo702 to the organization ATLAS-science.
# usage: GH_TOKEN=... move.sh NAME [NAME ...]      (names must be in repos.txt next to this file)
# For each: transfer -> wait -> Pages on -> own addresses rewritten in the files -> rebuild must be clean -> push.
# Atlas_Science and every name that is not in repos.txt are refused. Safe to run again: finished steps are skipped.
# Needs a CLASSIC token with scope repo: GitHub's transfer endpoint does not take fine-grained tokens.
set -uo pipefail
from=ZeboZebo702 to=ATLAS-science
here=$(cd "$(dirname "$0")" && pwd); failed=0
[ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is missing"; exit 1; }
work=$(mktemp -d)
for r in "$@"; do
  if [ "${r,,}" = atlas_science ] || ! grep -qxF "$r" "$here/repos.txt"; then echo "$r: REFUSED, not in repos.txt"; failed=1; continue; fi
  owner=$(gh api "repos/$from/$r" --jq .owner.login) || { echo "$r: NOT found"; failed=1; continue; }
  if [ "$owner" = "$from" ]; then
    open=$(gh api "repos/$from/$r/pulls?state=open" --jq length)
    [ "$open" = 0 ] || { echo "$r: SKIPPED, open pull requests: $open"; failed=1; continue; }
    gh api -X POST "repos/$from/$r/transfer" -f new_owner="$to" >/dev/null || { echo "$r: transfer FAILED"; failed=1; continue; }
  fi
  ok=; for _ in $(seq 30); do [ "$(gh api "repos/$to/$r" --jq .owner.login 2>/dev/null)" = "$to" ] && { ok=1; break; }; sleep 4; done
  [ -n "$ok" ] || { echo "$r: transfer not finished"; failed=1; continue; }
  gh api "repos/$to/$r/pages" >/dev/null 2>&1 || gh api -X POST "repos/$to/$r/pages" -f 'source[branch]=main' -f 'source[path]=/docs' >/dev/null || { echo "$r: Pages NOT on"; failed=1; }
  d="$work/$r"
  # main by name: some repositories have another default branch. Just after a transfer GitHub may answer 403 for a while.
  ok=; for _ in 1 2 3 4 5 6; do git clone -q --depth 1 -b main "https://x-access-token:$GH_TOKEN@github.com/$to/$r" "$d" && { ok=1; break; }; rm -rf "$d"; sleep 10; done
  [ -n "$ok" ] || { echo "$r: moved, but NOT cloned: addresses not changed"; failed=1; continue; }
  if (cd "$d" && "$here/rewrite.sh"); then
    if git -C "$d" diff --cached --quiet; then echo "$r: addresses are new already"; else
      git -C "$d" -c user.name=atlas-bot -c user.email=41898282+github-actions[bot]@users.noreply.github.com commit -qm "New home of the atlas: the ATLAS-science organization" &&
      git -C "$d" push -q origin HEAD:main || { echo "$r: push FAILED"; failed=1; continue; }
    fi
    echo "$r: moved -> https://atlas-science.github.io/$r/"
  else echo "$r: moved, but the rebuild differs: addresses NOT changed"; failed=1; fi
done
exit $failed

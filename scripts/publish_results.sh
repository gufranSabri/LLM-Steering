#!/bin/bash
# Rewrites docs/detsteer_results.md and pushes it to GitHub. Array tasks call it at once, so it holds a lock on the repo.
#
#   bash scripts/publish_results.sh <label>
cd "$(dirname "$0")/.." || exit 0
LABEL=${1:-update}
exec 9>.git/publish_results.lock
flock -w 900 9 || { echo "[publish] lock timeout"; exit 0; }
python3 scripts/detsteer_report.py >/dev/null || { echo "[publish] report failed"; exit 0; }
git add -f docs/detsteer_results.md
git commit -q -m "detsteer results: $LABEL" -- docs/detsteer_results.md || echo "[publish] nothing new to commit"
for attempt in 1 2 3; do
  if GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin HEAD:main; then
    echo "[publish] pushed ($LABEL)"
    exit 0
  fi
  GIT_TERMINAL_PROMPT=0 timeout 120 git pull -q --rebase --autostash origin main
  sleep 15
done
echo "[publish] push failed; the login-node pusher (scripts/push_loop.sh) retries"

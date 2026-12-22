#!/bin/bash
# Login-node fallback for compute nodes without GitHub access: pushes main every 10 minutes while it is ahead of origin, until killed.
#
#   nohup setsid bash scripts/push_loop.sh > slurm/push_loop.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
while true; do
  if [ -n "$(git rev-list origin/main..main 2>/dev/null)" ]; then
    (
      flock -w 300 9 || exit 0
      GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin main && echo "$(date '+%F %T') pushed" || echo "$(date '+%F %T') push failed"
    ) 9>.git/publish_results.lock
  fi
  sleep 600
done

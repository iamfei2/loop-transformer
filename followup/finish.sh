#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 9>>.runtime/p0b-report.lock
flock -n 9
sha256sum -c runs/p0b/frozen.sha256 runs/p0b/analysis.sha256 runs/p0b/extra.sha256
python -B -m followup.check
python -B -m followup.cost
for i in {1..100}; do
    if grep -q '"phase": "ERROR"' runs/p0b/*/status.json; then echo "worker error"; exit 1; fi
    if grep -q '^exit=0' runs/p0b/driver.log; then break; fi
    sleep 5
done
grep -q '^exit=0' runs/p0b/driver.log
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
python -B -m followup.replay
python -B -m followup.token_replay
python -B -m followup.diagnose
python -B -m followup.verify
python -B -m followup.cases\npython -B -m followup.publish
python -B -m followup.plot
date -u

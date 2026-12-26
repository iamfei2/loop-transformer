#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
mkdir -p runs/pilot1
exec 9>>.runtime/pilot1.lock
flock -n 9
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
done
python -B prepare.py
python -B guard.py {8..15}
date -u
pids=()
for d in {8..15}; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; exec timeout -k 60s 4h python -B probe.py) >>runs/pilot1/die$d.log 2>&1 &
    pids+=("$!")
done
echo "workers: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "workers finished fail=$fail"
exit "$fail"

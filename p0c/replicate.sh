#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 9>>.runtime/p0c2.lock
flock -n 9
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
done
sha256sum -c runs/p0c2/frozen.sha256
python -B -m p0c.confirm --prep
python -B guard.py {8..15}
date -u
pids=()
for d in {8..15}; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; exec timeout -k 45s 75m python -B -m p0c.confirm) >>runs/p0c2/die$d.log 2>&1 &
    pids+=("$!")
done
echo "workers: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "exit=$fail"
exit "$fail"

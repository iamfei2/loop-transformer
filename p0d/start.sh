#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 9>>.runtime/p0d.lock
flock -n 9
sha256sum -c runs/p0d/frozen.sha256
python -B -m p0d.common
grep -q SMOKED runs/p0d/preflight/status.json
ds=()
for d in {8..15}; do
    if [[ -f runs/p0d/$d/status.json ]] && grep -q COMPLETE runs/p0d/$d/status.json; then continue; fi
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
    ds+=("$d")
done
(( ${#ds[@]} )) || exit 0
python -B guard.py "${ds[@]}"
date -u
pids=()
for d in "${ds[@]}"; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; export VLLM_PORT=$((39100+d*10)); unset P0D_SMOKE_ONLY; exec timeout -k 45s 45m python -B -m p0d.worker) >>runs/p0d/die$d.log 2>&1 </dev/null &
    pids+=("$!")
done
echo "workers: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
date -u
echo "exit=$fail"
exit "$fail"

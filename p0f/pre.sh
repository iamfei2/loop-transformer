#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 9>>.runtime/p0f.lock
flock -n 9
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
done
sha256sum -c runs/p0f/pre.sha256
python -B -m p0f.core
python -B guard.py {8..15}
python -B -m p0f.watch "$$" >>.runtime/p0f-monitor.log 2>&1 </dev/null &
pids=()
for d in {8..15}; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; export VLLM_PORT=$((39700+d*10)); exec timeout -k 45s 18m python -B -m p0f.sample) >>".runtime/p0f-pre-$d.log" 2>&1 </dev/null &
    pids+=("$!")
done
printf 'workers %s\n' "${pids[*]}"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
echo "exit=$fail"
exit "$fail"

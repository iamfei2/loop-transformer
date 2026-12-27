#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
stage=$1
mode=$2
source env.sh cpu
[[ "$stage" = long || "$stage" = r1 || "$stage" = e2e ]]
[[ "$mode" = dev || "$mode" = official ]]
exec 9>>.runtime/p1.lock
flock -n 9
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
done
test ! -e runs/p1/PAUSE
sha256sum --quiet -c runs/p1/engine.sha256
duration=15m
if [[ "$mode" = official ]]; then
    sha256sum --quiet -c runs/p1/frozen.sha256
    python -B -m p1.audit gate "$stage"
    duration=5h
fi
if [[ "$stage" = r1 ]]; then
    sha256sum --quiet -c runs/p1/llama.sha256
fi
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
python -B guard.py {8..15}
date -u
python -B -m p1.watch "$$" >>.runtime/p1/monitor.log 2>&1 </dev/null &
pids=()
for d in {8..15}; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; export VLLM_PORT=$((40400+d*10)); exec timeout -k 45s "$duration" python -B -m p1.worker "$stage" "$mode") >>".runtime/p1/$stage-$mode-$d.log" 2>&1 </dev/null &
    pids+=("$!")
done
printf 'workers %s\n' "${pids[*]}"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
date -u
echo "exit=$fail"
exit "$fail"

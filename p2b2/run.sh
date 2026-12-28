#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
stage=$1
mode=$2
source env.sh cpu
[[ "$stage" = r1 || "$stage" = e2e ]]
[[ "$mode" = smoke || "$mode" = confirm ]]
exec 9>>.runtime/p2b2.lock
flock -w 20 9
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -w 20 "$fd"
done
test ! -e runs/p2b2/PAUSE
sha256sum --quiet -c runs/p2b2/engine.sha256
sha256sum --quiet -c runs/p1/engine.sha256 runs/p2/engine.sha256
duration=15m
if [[ "$mode" != smoke ]]; then
    sha256sum --quiet -c runs/p2b2/frozen.sha256
    python -B -m p2b2.audit guard "$mode"
    duration=6h
fi
if [[ "$stage" = r1 ]]; then
    sha256sum --quiet -c runs/p1/llama.sha256
else
    sha256sum --quiet -c inputs/model.sha256
fi
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
python -B guard.py {8..15}
date -u
python -B -m p2b2.watch "$$" >>.runtime/p2b2/monitor.log 2>&1 </dev/null &
pids=()
for d in {8..15}; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; export VLLM_PORT=$((40800+d*10)); exec timeout -k 45s "$duration" python -B -m p2b2.worker "$stage" "$mode") >>".runtime/p2b2/$stage-$mode-$d.log" 2>&1 </dev/null &
    pids+=("$!")
done
printf 'workers %s\n' "${pids[*]}"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
date -u
echo "exit=$fail"
exit "$fail"

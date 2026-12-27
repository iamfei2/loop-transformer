#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
mode=$1
source env.sh cpu
[[ "$mode" = dev || "$mode" = official ]]
exec 9>>.runtime/p0g.lock
flock -n 9
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
done
test ! -e runs/p0g/PAUSE
sha256sum -c --quiet runs/p0g/dev.sha256
python -B -m unittest p0g.test_stream
duration=15m
if [[ "$mode" = official ]]; then
    sha256sum -c --quiet runs/p0g/frozen.sha256
    sha256sum -c --quiet runs/p0g/official/data.sha256
    python -B -m p0g.gate verify
    duration=6h
fi
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
python -B guard.py {8..15}
date -u
python -B -m p0g.watch "$$" >>.runtime/p0g/monitor.log 2>&1 </dev/null &
pids=()
for d in {8..15}; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; export VLLM_PORT=$((40200+d*10)); exec timeout -k 45s "$duration" python -B -m p0g.worker "$mode") >>".runtime/p0g/$mode-$d.log" 2>&1 </dev/null &
    pids+=("$!")
done
printf 'workers %s\n' "${pids[*]}"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
date -u
echo "exit=$fail"
exit "$fail"

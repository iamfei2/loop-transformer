#!/bin/bash
# Targeted retry after a TCPStore bind failure during engine startup.
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 9>>.runtime/p0c2.lock
flock -w 1200 9
exec 8>>.runtime/9.lock
flock -n 8
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
r=runs/p0c2
sha256sum -c "$r/frozen.sha256"
test "$(tail -1 "$r/driver.log")" = exit=1
grep -q 'EADDRINUSE' "$r/9/status.json"
test ! -e "$r/9/initial.json"
test ! -e "$r/9/status.failed.json"
for d in 8 {10..15}; do grep -q COMPLETE "$r/$d/status.json"; done
python -B guard.py 9
cp "$r/9/status.json" "$r/9/status.failed.json"
date -u
(source env.sh 9; export VLLM_PORT=38929; exec timeout -k 45s 75m python -B -m p0c.confirm) >> "$r/die9.retry.log" 2>&1 </dev/null &
worker=$!
echo "worker=$worker"
for i in {1..60}; do
    if ! grep -q ERROR "$r/9/status.json"; then break; fi
    sleep 1
done
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
(timeout -k 5s 75m python -B -m p0c.observe) >> "$r/monitor.log" 2>&1 </dev/null &
watcher=$!
fail=0
wait "$worker" || fail=1
wait "$watcher" || fail=1
date -u
echo "exit=$fail"
exit "$fail"

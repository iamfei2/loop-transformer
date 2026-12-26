#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
r=runs/p0e
stage=$1
case "$stage" in
    initial) mod=initial; doneflag=READY ;;
    queue) mod=worker; doneflag=COMPLETE ;;
    *) exit 1 ;;
esac
exec 9>>.runtime/p0e.lock
flock -n 9
sha256sum -c "$r/initial.sha256"
python -B -m p0e.core
if test "$stage" = queue; then
    sha256sum -c "$r/queue.sha256"
    python -B -m p0e.check_initial
fi
ds=()
for d in {8..15}; do
    if [[ "$stage" = initial && -f "$r/$d/initial1.json" && -f "$r/$d/initial0.json" ]]; then continue; fi
    if [[ -f "$r/$d/status.json" ]] && grep -q "$doneflag" "$r/$d/status.json"; then continue; fi
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
    ds+=("$d")
done
(( ${#ds[@]} )) || exit 0
python -B guard.py "${ds[@]}"
if test -f "$r/end-$stage"; then mv "$r/end-$stage" "$r/end-$stage-$(date +%s)"; fi
timeout 45m python -B -m p0e.watch "$stage" >>"$r/monitor.log" 2>&1 </dev/null &
mon=$!
date -u
pids=()
for d in "${ds[@]}"; do
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    (source env.sh "$d"; export VLLM_PORT=$((39500+d*10)); exec timeout -k 45s 43m python -B -m "p0e.$mod") >>"$r/$stage-$d.log" 2>&1 </dev/null &
    pids+=("$!")
done
echo "workers: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
date -u
echo "$fail" >"$r/end-$stage"
wait "$mon" || echo "monitor ended with error"
echo "exit=$fail"
exit "$fail"

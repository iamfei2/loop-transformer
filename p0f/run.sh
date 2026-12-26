#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 9>>.runtime/p0f.lock
flock -n 9
sha256sum --quiet -c runs/p0f/pre.sha256
sha256sum --quiet -c runs/p0f/engine.sha256
python -B -m p0f.core
python -B -m unittest p0f.test_stream
test ! -e runs/p0f/PAUSE
export P0F_END="$(python -B -c 'from p0f.core import *;print(get(F/"window.json")["end"])')"
python -B - <<'PY'
from p0f.check import *
q=get(F/'questions.json')
for d in DIES:
    root=folder(0,d)
    assert verified(F/f'preflight-{d}.json')
    assert all(verified(root/f'initial{i}.json') for i in (0,1))
    data=initial_block(0,d,q,lambda name:get(root/name))
    print(d,'initial verified',len(data),[len(x) for x in groups(data)])
PY
for d in {8..15}; do
    exec {fd}>>.runtime/$d.lock
    flock -n "$fd"
done
python -B -m p0f.watch "$$" >>.runtime/p0f-monitor.log 2>&1 </dev/null &
for attempt in 1 2; do
    ds=()
    for d in {8..15}; do
        test -e "runs/p0f/w17/$d/complete.sha" || ds+=("$d")
    done
    if (( ${#ds[@]} == 0 )); then echo 'COMPLETE'; exit 0; fi
    if [[ -f runs/p0f/PAUSE ]] || (( P0F_END - $(date +%s) < 240 )); then echo 'WINDOW_OR_PAUSE'; exit 0; fi
    if (( attempt == 2 )); then sleep 30; fi
    cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
    python -B guard.py "${ds[@]}"
    sha256sum --quiet -c runs/p0f/engine.sha256
    date -u
    pids=()
    for d in "${ds[@]}"; do
        cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
        (source env.sh "$d"; export VLLM_PORT=$((39800+d*10)); exec timeout -k 40s "$((P0F_END - $(date +%s)))s" python -B -m p0f.worker) >>".runtime/p0f-$d.log" 2>&1 </dev/null &
        pids+=("$!")
    done
    printf 'workers %s\n' "${pids[*]}"
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    date -u
    if (( fail == 0 )); then break; fi
done
echo "exit=$fail"
exit "$fail"

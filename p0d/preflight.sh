#!/bin/bash
set -eo pipefail
cd /root/projects/p0_ttc
source env.sh cpu
exec 8>>.runtime/8.lock
flock -n 8
python -B -m p0d.common
python -B guard.py 8
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
source env.sh 8
export VLLM_PORT=39180 P0D_SMOKE_ONLY=1
timeout -k 30s 5m python -B -c 'from p0d.worker import execute,R;execute(8,R/"preflight")'

set -eo pipefail
test "$(pwd -P)" = /root/projects/p0_ttc
cat /root/projects/BridgeLoop/AGENTS.md >/dev/null
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PATH="/root/ascend-venv/bin:$PATH"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export ASCEND_RT_VISIBLE_DEVICES="" NPU_DIES=""
runtime="$PWD/.runtime/${1:-cpu}"
[[ "$(realpath -m "$runtime")" = "$runtime" ]]
mkdir -p "$runtime"/{cache,tmp,home,logs}
export HOME="$runtime/home" XDG_CACHE_HOME="$runtime/cache" TMPDIR="$runtime/tmp" HF_HOME="$runtime/hf" VLLM_CACHE_ROOT="$runtime/vllm" VLLM_CONFIG_ROOT="$runtime/config" VLLM_RPC_BASE_PATH="$runtime/tmp" ASCEND_WORK_PATH="$runtime" ASCEND_PROCESS_LOG_PATH="$runtime/logs" ASCEND_CACHE_PATH="$runtime/cache" ASCEND_SLOG_PRINT_TO_STDOUT=0
if [[ "${1:-cpu}" =~ ^(8|9|1[0-5])$ ]]; then
  export ASCEND_RT_VISIBLE_DEVICES=$1 NPU_DIES=$1
  export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((37100+$1)) HCCL_IF_BASE_PORT=$((47000+200*$1))
fi

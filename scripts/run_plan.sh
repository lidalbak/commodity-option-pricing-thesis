#!/bin/bash
# Train every run of a plan on the GPUs of this machine.
#
#   scripts/run_plan.sh plans/lstm-main "0 1" 8
#
# starts 8 workers on each of GPUs 0 and 1 (CUDA_VISIBLE_DEVICES); worker k of n trains runs k, k+n, ...
# Finished runs are skipped, so the script can be started again after an interruption or a failure
# (failures are listed in <plan>/failures/). Small networks leave most of a GPU idle, so several
# workers per GPU are much faster than one; the thesis used 8 per GPU under CUDA MPS
# (set MPS=1 to start the MPS daemon, which lets the workers share the GPU without time slicing).
# Exact results depend on the GPU model (see README, Reproducibility).
set -euo pipefail
PLAN=$1 GPUS=$2 PER_GPU=${3:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${MPS:-0}" = 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/mps-$USER/pipe}
  export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/mps-$USER/log}
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d 2>/dev/null || true
fi
mkdir -p "$PLAN/logs"
read -r -a gpus <<< "$GPUS"
workers=$(( ${#gpus[@]} * PER_GPU )) index=0 pids=()
for gpu in "${gpus[@]}"; do
  for ((w = 0; w < PER_GPU; w++)); do
    CUDA_VISIBLE_DEVICES=$gpu python -m commodity_options.plans work "$PLAN" --worker $index --workers $workers \
      > "$PLAN/logs/worker-$index.log" 2>&1 &
    pids+=($!) index=$((index + 1))
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date -u +%FT%TZ) $PLAN: workers finished ($(find "$PLAN/done" -name "*.json" 2>/dev/null | wc -l) runs complete)"
exit $status

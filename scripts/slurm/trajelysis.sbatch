#!/usr/bin/env bash
# Run GPU stages of a Trajelysis run, one shard per GPU.
#
#   RUN=runs/<name> STAGES="sample branch capture" sbatch scripts/slurm/trajelysis.sbatch
#
# To split one run across several jobs, give each the total shard count and its first shard:
#   RUN=... SHARDS=8 OFFSET=0 sbatch ...;  RUN=... SHARDS=8 OFFSET=4 sbatch ...
#
# Defaults target Jean-Zay H100 dev nodes (2 h). Override with sbatch flags.
#SBATCH --job-name=trajelysis
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${RUN:?set RUN to the run folder}"
STAGES=${STAGES:-"sample branch capture"}

if command -v module >/dev/null 2>&1 || [[ -r /etc/profile.d/z_modules.sh ]]; then
  source /etc/profile.d/z_modules.sh 2>/dev/null || true
  module purge
  module load arch/h100 pytorch-gpu/py3/2.13.0
fi
# math-verify and its parser are pure Python, copied to .pydeps (not in the module).
export PYTHONPATH="$PWD/src:$PWD/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRAJELYSIS_MODEL_ROOT=${TRAJELYSIS_MODEL_ROOT:-${DSDIR:+$DSDIR/HuggingFace_Models}}
# Compiler caches go to node-local memory, never to the shared file system.
export VLLM_CACHE_ROOT=/dev/shm/$USER/vllm TRITON_CACHE_DIR=/dev/shm/$USER/triton \
       TORCHINDUCTOR_CACHE_DIR=/dev/shm/$USER/inductor HF_HOME=/dev/shm/$USER/hf
mkdir -p logs "$VLLM_CACHE_ROOT"

gpus=$(nvidia-smi -L | wc -l)
SHARDS=${SHARDS:-$gpus}
OFFSET=${OFFSET:-0}
for stage in $STAGES; do
  echo "== $stage on $gpus GPUs, shards $OFFSET-$((OFFSET + gpus - 1)) of $SHARDS: $(date)"
  pids=()
  for ((i = 0; i < gpus; i++)); do
    # Stagger starts: vLLM engines launched together can pick the same free port and fail with EADDRINUSE.
    (( i > 0 )) && sleep 30
    CUDA_VISIBLE_DEVICES=$i python -m trajelysis.cli "$stage" "$RUN" --shard "$((OFFSET + i))/$SHARDS" \
      > "logs/${SLURM_JOB_ID:-local}-$stage-$i.log" 2>&1 &
    pids+=($!)
  done
  # Heartbeat: echo each shard's latest progress line every 10 min into the job log.
  ( while sleep 600; do
      for f in logs/${SLURM_JOB_ID:-local}-$stage-*.log; do
        echo "$(date +%H:%M) $f: $(tail -c 400 "$f" | tr '\r' '\n' | grep -a -E 'Processed|traces:|branches:|capture:' | tail -1 | cut -c1-90)"
      done
    done ) &
  beat=$!
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  kill "$beat" 2>/dev/null || true
  tail -n 3 logs/${SLURM_JOB_ID:-local}-$stage-*.log
  if [[ $status != 0 ]]; then echo "$stage failed" >&2; exit 1; fi
done
echo "== done: $(date)"

#!/bin/bash
#SBATCH --job-name=start_4gpu_server
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --time=5:20:00
#SBATCH --output=_logs/start_4gpu_server_%j.log
#SBATCH --partition=a100

set -euo pipefail
mkdir -p _logs

echo "Start time: $(date)"
echo "HOSTNAME: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-}"
echo "SLURMD_NODENAME: ${SLURMD_NODENAME:-}"
echo "SLURM_JOB_GPUS: ${SLURM_JOB_GPUS:-unset}"
echo "SLURM_STEP_GPUS: ${SLURM_STEP_GPUS:-unset}"
echo "SLURM_GPUS_ON_NODE: ${SLURM_GPUS_ON_NODE:-unset}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "NVIDIA_VISIBLE_DEVICES: ${NVIDIA_VISIBLE_DEVICES:-unset}"

start_time=$(date +%s)

source /scratch/jeisner1/ssaigan1/venvs/coop/bin/activate

# dir defaults:
export HF_HOME=/scratch/jeisner1/models/hf
export TRANSFORMERS_CACHE=/scratch/jeisner1/models/hf
export HF_HUB_CACHE=/scratch/jeisner1/models/hf/hub
# secrets:
source .env

# model/server config:

# qwen2.5-3b-instruct:
# export MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
# export SERVED_ALIAS="${SERVED_ALIAS:-qwen-2.5-3b-ins}"

# llama-3.1-8b-instruct:
# export MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
# export SERVED_ALIAS="llama-3.1-8b-ins"

# qwen3.6-27B: (thinking)
# export MODEL_ID="Qwen/Qwen3.6-27B"
# export SERVED_ALIAS="qwen-3.6-27b"

# Qwen3-Coder-Next: (non-thinking)
export MODEL_ID="Qwen/Qwen3-Coder-Next"
export SERVED_ALIAS="qwen-3-coder-next"

# vLLM config:
export VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
export VLLM_PORT="${VLLM_PORT:-8000}"

export LITELLM_HOST="${LITELLM_HOST:-127.0.0.1}"
export LOCAL_TUNNEL_PORT="${LOCAL_TUNNEL_PORT:-18003}"
export LITELLM_PORT="${LITELLM_PORT:-8003}"

export TENSOR_PARALLEL_SIZE=4
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

# Optional memory limiters. Leave unset for model defaults.
# export MAX_MODEL_LEN=8192
# export VLLM_MAX_NUM_SEQS=16
# export VLLM_MAX_NUM_BATCHED_TOKENS=8192

srun --ntasks=1 python3 start_server.py

end_time=$(date +%s)
elapsed_time=$((end_time - start_time))
echo "End time: $(date)"
elapsed_hms=$(printf '%02d:%02d:%02d\n' $((elapsed_time/3600)) $(((elapsed_time%3600)/60)) $((elapsed_time%60)))
echo "Run completed in $elapsed_hms"

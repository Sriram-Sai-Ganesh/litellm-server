# litellm-server

Start a vLLM model server inside a Slurm job, put LiteLLM in front of it, and access the model through an OpenAI-compatible `/v1` API.

## What Is Here

- `start_server.py`: launches vLLM, waits for it to become healthy, writes a generated LiteLLM config, launches LiteLLM, and prints the SSH tunnel command.
- `start_1gpu_server.bash`: Slurm launcher preset for a 1-GPU model.
- `start_2gpu_server.bash`: Slurm launcher preset for a 2-GPU tensor-parallel model.
- `start_4gpu_server.bash`: Slurm launcher preset for a 4-GPU tensor-parallel model.
- `test_client.py`: small OpenAI client smoke test for the tunneled LiteLLM endpoint.
- `requirements.txt`: Python dependencies.

Generated YAML configs, logs, local secrets, and cache files are ignored by Git.

## Setup

1. Clone the repo.

```bash
git clone git@github.com:Sriram-Sai-Ganesh/litellm-server.git
cd litellm-server
```

2. Create or activate a Python environment on the cluster.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Create a local `.env` file. Do not commit this file.

```bash
LITELLM_MASTER_KEY=sk-local-change-me
HF_TOKEN=your_huggingface_token_if_needed
```

`LITELLM_MASTER_KEY` is required. `HF_TOKEN` is optional unless the selected model requires Hugging Face authentication.

4. Edit the Slurm launcher you plan to use.

Update these fields as needed:

- virtualenv path in `source .../bin/activate`
- `#SBATCH --partition`
- `#SBATCH --time`
- `MODEL_ID`
- `SERVED_ALIAS`
- `TENSOR_PARALLEL_SIZE`
- optional memory controls such as `MAX_MODEL_LEN`, `VLLM_MAX_NUM_SEQS`, and `VLLM_MAX_NUM_BATCHED_TOKENS`

## Run On Slurm

Pick the launcher that matches the GPU count:

```bash
sbatch start_1gpu_server.bash
sbatch start_2gpu_server.bash
sbatch start_4gpu_server.bash
```

Watch the job log:

```bash
tail -f _logs/start_4gpu_server_<jobid>.log
```

When startup succeeds, the log prints:

- compute node hostname
- SSH tunnel command
- local `OPENAI_BASE_URL`
- served model alias
- vLLM and LiteLLM log paths

## Connect From Your Local Machine

Run the tunnel command printed by the job. It will look like this:

```bash
ssh -N -L 18003:127.0.0.1:8003 <compute-node>
```

Then configure your local client shell:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:18003/v1
export LITELLM_MASTER_KEY=sk-local-change-me
export MODEL=qwen-3-coder-next
```

Use the exact port and model alias printed by the Slurm job if they differ from the examples above.

## Smoke Test

With the tunnel running:

```bash
python3 test_client.py
```

The script sends one chat completion request through LiteLLM to the vLLM backend.

## Direct Script Usage

Inside an interactive allocation, you can run the orchestrator without `sbatch`:

```bash
source .env
python3 start_server.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --served-alias qwen-2.5-3b-ins \
  --tensor-parallel-size 1
```

Most options can also be set with environment variables, including `MODEL_ID`, `SERVED_ALIAS`, `VLLM_PORT`, `LITELLM_PORT`, `LOCAL_TUNNEL_PORT`, `GPU_MEMORY_UTILIZATION`, and `STARTUP_TIMEOUT_S`.

## Troubleshooting

- If startup fails, inspect the recent vLLM and LiteLLM logs printed by `start_server.py`.
- If the requested port is busy, the script automatically chooses a nearby free port and prints it.
- If vLLM reports GPU memory errors, try a smaller model, lower `GPU_MEMORY_UTILIZATION`, set `MAX_MODEL_LEN`, reduce `VLLM_MAX_NUM_SEQS`, or request more GPUs.
- If tool calling is needed, leave `VLLM_TOOL_CALL_PARSER=auto` or set it explicitly for the model.

# litellm-server

Runs a vLLM inference server inside a Slurm job with a LiteLLM proxy in front, exposing an OpenAI-compatible `/v1` API.

## Files

| File | Purpose |
|---|---|
| `launch.py` | Submit a job: reads a model YAML, creates a run directory, calls `sbatch` |
| `slurm_job.bash` | Generic Slurm template — never edit for per-model config |
| `models/` | One YAML preset per model |
| `defaults.yaml` | Cluster-wide defaults; any key can be overridden in a model YAML |
| `start_server.py` | Runs inside the job — starts vLLM, waits, starts LiteLLM, prints tunnel command |
| `chat.py` | Interactive terminal chat client; auto-discovers the latest run |
| `test_client.py` | One-shot smoke test via the OpenAI SDK |

Each run gets its own directory under `_logs/` (e.g. `_logs/2026-06-02_14-15-00_qwen-3-coder-next/`) containing the Slurm log, vLLM log, LiteLLM log, generated config, and connection info.

## Setup

```bash
git clone git@github.com:Sriram-Sai-Ganesh/litellm-server.git
cd litellm-server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` (do not commit):
```
LITELLM_MASTER_KEY=sk-local-change-me
HF_TOKEN=your_huggingface_token_if_needed   # only needed for gated models
```

Edit `defaults.yaml` to set your cluster paths (`venv`, `hf_home`, `partition`).

## Launching a Server

```bash
python launch.py models/qwen-3-coder-next.yaml
python launch.py models/qwen-3-coder-next.yaml --dry-run   # preview only
```

Output:
```
Submitted batch job 1510919
Run dir:  _logs/2026-06-02_14-15-00_qwen-3-coder-next
Watch:    tail -f _logs/2026-06-02_14-15-00_qwen-3-coder-next/slurm_*.log
```

When the server is ready the log prints the SSH tunnel command and `OPENAI_BASE_URL`.

## Adding a Model

Create `models/my-model.yaml`:
```yaml
model_id: org/ModelName
served_alias: my-model
tensor_parallel_size: 2

# Optional overrides (see defaults.yaml for all keys):
# job_time: "4:00:00"
# max_model_len:
# gpu_memory_utilization: 0.90
```

Then `python launch.py models/my-model.yaml`.

## Chat

With the server running (tunnel open if connecting from your local machine):

```bash
python chat.py                          # connect to latest run automatically
python chat.py --system "Be concise."   # custom system prompt
python chat.py --run-dir _logs/2026-06-02_14-15-00_qwen-3-coder-next   # specific run
```

`chat.py` reads connection details from the run's `run_info.yaml`. If it detects you're on a different host than the server node, it prints the tunnel command and expects the tunnel to be open.

Commands inside the chat loop:
- `/clear` — reset conversation history (keeps system prompt)
- `/exit` — quit
- `Ctrl-C` — interrupt current generation
- `Ctrl-D` — quit

Thinking-model output (`<think>...</think>`) is rendered in a collapsed dim panel; the response is rendered as Markdown.

## Smoke Test

```bash
python test_client.py
```

Sends one chat completion through LiteLLM to verify the stack is working.

## Direct Usage (no Slurm)

Inside an interactive allocation:
```bash
source .env
python start_server.py --model Qwen/Qwen2.5-3B-Instruct --served-alias qwen-2.5-3b-ins --tensor-parallel-size 1
```

All options are also settable via env vars: `MODEL_ID`, `SERVED_ALIAS`, `TENSOR_PARALLEL_SIZE`, `VLLM_PORT`, `LITELLM_PORT`, `LOCAL_TUNNEL_PORT`, `GPU_MEMORY_UTILIZATION`, `STARTUP_TIMEOUT_S`, `RUN_DIR`.

## Troubleshooting

- **Startup fails** — inspect `_logs/<run>/vllm.log` and `litellm.log`.
- **Port conflict** — the script auto-selects a nearby free port and prints it.
- **GPU OOM** — lower `gpu_memory_utilization`, set `max_model_len`, reduce `max_num_seqs`, or use more GPUs.
- **Tool calling** — set `tool_call_parser: auto` in the model YAML (default) or specify the parser explicitly.

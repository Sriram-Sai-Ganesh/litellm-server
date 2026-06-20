#!/usr/bin/env python3
"""Submit a vLLM + LiteLLM inference server to Slurm.

Usage:
    python launch.py models/qwen-3-next-80b-a3b-instruct.yaml
    python launch.py models/llama-3.1-8b-instruct.yaml --dry-run
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

os.environ["TZ"] = "America/New_York"
time.tzset()
DEFAULTS_FILE = Path(__file__).parent / "defaults.yaml"


def load_yaml(path: Path, label: str = "config") -> dict:
    with path.open() as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        print(f"ERROR: {path} does not contain a YAML mapping.", file=sys.stderr)
        sys.exit(1)
    return cfg


def require(cfg: dict, key: str, path: Path) -> str:
    if key not in cfg or cfg[key] is None:
        print(f"ERROR: {path} is missing required field: {key!r}", file=sys.stderr)
        sys.exit(1)
    return str(cfg[key])


def main() -> None:
    p = argparse.ArgumentParser(
        description="Submit a vLLM + LiteLLM inference job to Slurm.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python launch.py models/qwen-3-coder-next.yaml",
    )
    p.add_argument(
        "model_config",
        help="Path to a model YAML preset (e.g. models/qwen-3-coder-next.yaml)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sbatch command and key environment without submitting.",
    )
    args = p.parse_args()

    if not DEFAULTS_FILE.exists():
        print(f"ERROR: defaults config not found: {DEFAULTS_FILE}", file=sys.stderr)
        sys.exit(1)

    model_path = Path(args.model_config)
    if not model_path.exists():
        print(f"ERROR: model config not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    # Merge: defaults.yaml is the base; model YAML overrides any key it sets.
    defaults = load_yaml(DEFAULTS_FILE)
    model_cfg = load_yaml(model_path)
    cfg = {**defaults, **model_cfg}

    model_id = require(cfg, "model_id", model_path)
    served_alias = require(cfg, "served_alias", model_path)
    tensor_parallel_size = int(require(cfg, "tensor_parallel_size", model_path))

    job_time = str(cfg["job_time"])
    cpus_per_task = int(cfg["cpus_per_task"])
    qos = str(cfg.get("qos", "interactive"))
    account = str(cfg.get("account", "m4789_g"))
    constraint = str(cfg.get("constraint", "gpu&hbm80g"))
    logs_dir = Path(str(cfg["logs_dir"]))
    venv = os.path.expandvars(str(cfg["venv"]))
    hf_home = os.path.expandvars(str(cfg["hf_home"]))

    # Create a timestamped run directory on the shared filesystem so both the
    # login node (launch.py) and the compute node (slurm_job.bash) see it.
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = (logs_dir / f"{timestamp}_{served_alias}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build the job's environment from the current shell plus merged config.
    env = os.environ.copy()
    env.update(
        {
            "MODEL_ID": model_id,
            "SERVED_ALIAS": served_alias,
            "TENSOR_PARALLEL_SIZE": str(tensor_parallel_size),
            "RUN_DIR": str(run_dir),
            "VENV_PATH": venv,
            "HF_HOME": hf_home,
            "TRANSFORMERS_CACHE": hf_home,
            "HF_HUB_CACHE": str(Path(hf_home) / "hub"),
        }
    )

    # Optional vLLM / LiteLLM settings forwarded from the merged config
    optional = {
        "GPU_MEMORY_UTILIZATION": cfg.get("gpu_memory_utilization"),
        "MAX_MODEL_LEN": cfg.get("max_model_len"),
        "VLLM_MAX_NUM_SEQS": cfg.get("max_num_seqs"),
        "VLLM_MAX_NUM_BATCHED_TOKENS": cfg.get("max_num_batched_tokens"),
        "VLLM_DTYPE": cfg.get("vllm_dtype"),
        "VLLM_QUANTIZATION": cfg.get("vllm_quantization"),
        "VLLM_TOOL_CALL_PARSER": cfg.get("tool_call_parser"),
        "STARTUP_TIMEOUT_S": cfg.get("startup_timeout_s"),
        "VLLM_PORT": cfg.get("vllm_port"),
        "LITELLM_PORT": cfg.get("litellm_port"),
        "LOCAL_TUNNEL_PORT": cfg.get("local_tunnel_port"),
    }
    for key, val in optional.items():
        if val is not None:
            env[key] = str(val)
    sbatch_cmd = [
        "sbatch",
        f"--job-name=serve_{served_alias}",
        "--nodes=1",
        f"--qos={qos}",
        f"--constraint={constraint}",
        f"--account={account}",
        "--ntasks-per-node=1",
        f"--cpus-per-task={cpus_per_task}",
        f"--gpus-per-task={tensor_parallel_size}",
        f"--time={job_time}",
        f"--output={run_dir}/slurm_%j.log",
        "slurm_job.bash",
    ]

    if args.dry_run:
        print("DRY RUN — sbatch command:")
        print("  " + " \\\n    ".join(sbatch_cmd))
        print(f"\nRun dir: {run_dir}")
        key_env = {
            "MODEL_ID": env["MODEL_ID"],
            "SERVED_ALIAS": env["SERVED_ALIAS"],
            "TENSOR_PARALLEL_SIZE": env["TENSOR_PARALLEL_SIZE"],
            "RUN_DIR": env["RUN_DIR"],
            "VENV_PATH": env["VENV_PATH"],
            "HF_HOME": env["HF_HOME"],
        }
        key_env.update({k: env[k] for k in optional if k in env})
        print("\nKey environment:")
        for k, v in key_env.items():
            print(f"  {k}={v}")
        return

    result = subprocess.run(sbatch_cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: sbatch failed:\n{result.stderr}", file=sys.stderr)
        sys.exit(result.returncode)

    print(result.stdout.strip())
    print(f"Run dir:  {run_dir}")
    print(f'Watch:\nwatch -n1 "tail -n 25 {run_dir}/slurm_*.log"')


if __name__ == "__main__":
    main()

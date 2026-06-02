#!/usr/bin/env python3

import argparse
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Optional

import httpx
import yaml

OOM_PATTERNS = [
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "out of memory",
    "No available memory for the cache blocks",
    "GPU memory",
    "CUDA error",
]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def port_is_free(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(host: str, preferred_port: int, search_span: int = 200) -> int:
    """
    Try preferred_port first, then nearby ports, then ask the OS for an ephemeral port.

    Note: there is a small race between checking and the server binding,
    but this is good enough for Slurm jobs unless many jobs start at once.
    """
    if port_is_free(host, preferred_port):
        return preferred_port

    for port in range(preferred_port + 1, preferred_port + search_span + 1):
        if port_is_free(host, port):
            return port

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def getenv(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def getenv_bool(name: str, default: bool) -> bool:
    value = getenv(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False

    log(f"ERROR: {name} must be a boolean value, got {value!r}.")
    sys.exit(2)


def require_env(name: str) -> str:
    value = getenv(name)
    if not value:
        log(f"ERROR: required environment variable {name} is not set.")
        sys.exit(2)
    return value


def tail_file(path: Path, n: int = 80) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])


def looks_like_oom(text: str) -> bool:
    lower = text.lower()
    return any(pattern.lower() in lower for pattern in OOM_PATTERNS)


def infer_tool_call_parser(model: str) -> Optional[str]:
    """Pick a vLLM tool-call parser for the model IDs used by this repo."""
    model_name = model.lower()

    if "qwen3-coder" in model_name or "qwen3_coder" in model_name:
        return "qwen3_coder"

    if (
        "qwen3.6" in model_name
        or "qwen3.5" in model_name
        or "qwen3-6" in model_name
        or "qwen3-5" in model_name
    ):
        return "qwen3_xml"

    if "qwen2.5" in model_name or "qwen2-5" in model_name or "qwq" in model_name:
        return "hermes"

    if "llama-3" in model_name or "llama3" in model_name:
        return "llama3_json"

    return None


def resolve_tool_call_parser(model: str, configured_parser: Optional[str]) -> Optional[str]:
    if configured_parser is None:
        return None

    parser = configured_parser.strip()
    if parser.lower() in {"", "none", "off", "false", "0"}:
        return None

    if parser.lower() == "auto":
        return infer_tool_call_parser(model)

    return parser


def wait_for_http(
    url: str,
    process: subprocess.Popen,
    name: str,
    log_path: Path,
    timeout_s: int,
    headers: Optional[dict] = None,
) -> None:
    log(f"Waiting for {name} at {url}")
    start = time.time()
    last_error = None

    while time.time() - start < timeout_s:
        rc = process.poll()
        if rc is not None:
            log(f"ERROR: {name} exited early with return code {rc}.")
            output = tail_file(log_path)
            if output:
                print("\n----- recent server log -----", flush=True)
                print(output, flush=True)
                print("----- end recent server log -----\n", flush=True)
            if looks_like_oom(output):
                log(
                    "Likely GPU memory/model-fit failure. Try a smaller model, lower "
                    "--gpu-memory-utilization, lower --max-model-len, quantization, "
                    "or request a larger GPU."
                )
            sys.exit(rc if rc != 0 else 1)

        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.get(url, headers=headers)
                if r.status_code < 500:
                    log(f"{name} is ready: HTTP {r.status_code}")
                    return
                last_error = f"HTTP {r.status_code}: {r.text[:300]}"
        except Exception as e:
            last_error = repr(e)

        time.sleep(2)

    log(f"ERROR: timed out waiting for {name}. Last error: {last_error}")
    output = tail_file(log_path)
    if output:
        print("\n----- recent server log -----", flush=True)
        print(output, flush=True)
        print("----- end recent server log -----\n", flush=True)
    if looks_like_oom(output):
        log(
            "Likely GPU memory/model-fit failure. Try a smaller model, lower "
            "--gpu-memory-utilization, lower --max-model-len, quantization, "
            "or request a larger GPU."
        )
    sys.exit(1)


def terminate_process(proc: Optional[subprocess.Popen], name: str) -> None:
    if proc is None or proc.poll() is not None:
        return

    log(f"Stopping {name}...")
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        log(f"{name} did not terminate; killing...")
        proc.kill()
        proc.wait(timeout=20)


def write_run_info(
    path: Path,
    hostname: str,
    served_alias: str,
    litellm_port: int,
    local_tunnel_port: int,
) -> None:
    info = {
        "hostname": hostname,
        "served_alias": served_alias,
        "litellm_port": litellm_port,
        "local_tunnel_port": local_tunnel_port,
    }
    path.write_text(yaml.safe_dump(info, sort_keys=False))
    log(f"Wrote run info to {path}")


def write_litellm_config(
    path: Path,
    served_alias: str,
    vllm_base_url: str,
    litellm_master_key: str,
) -> None:
    config = {
        "model_list": [
            {
                "model_name": served_alias,
                "litellm_params": {
                    "model": f"hosted_vllm/{served_alias}",
                    "api_base": vllm_base_url,
                    "api_key": "EMPTY",
                },
            }
        ],
        "general_settings": {
            "master_key": litellm_master_key,
        },
        "litellm_settings": {
            "drop_params": True,
            "set_verbose": False,
        },
    }

    path.write_text(yaml.safe_dump(config, sort_keys=False))
    log(f"Wrote LiteLLM config to {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Start vLLM + LiteLLM inside a Slurm job.")

    p.add_argument("--model", default=getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct"))
    p.add_argument("--served-alias", default=getenv("SERVED_ALIAS", "qwen-2.5-3b-ins"))

    p.add_argument("--vllm-host", default=getenv("VLLM_HOST", "127.0.0.1"))
    p.add_argument("--vllm-port", type=int, default=int(getenv("VLLM_PORT", "8000")))
    p.add_argument(
        "--local-tunnel-port",
        type=int,
        default=int(getenv("LOCAL_TUNNEL_PORT", "18003")),
        help="Local machine port to use in the printed SSH tunnel command.",
    )
    p.add_argument("--litellm-host", default=getenv("LITELLM_HOST", "127.0.0.1"))
    p.add_argument(
        "--litellm-port", type=int, default=int(getenv("LITELLM_PORT", "8003"))
    )

    p.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=int(getenv("TENSOR_PARALLEL_SIZE", "1")),
    )
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(getenv("GPU_MEMORY_UTILIZATION", "0.90")),
    )

    p.add_argument(
        "--max-model-len",
        default=getenv("MAX_MODEL_LEN"),
        help="Optional. Omit to use model default.",
    )
    p.add_argument(
        "--dtype",
        default=getenv("VLLM_DTYPE", "auto"),
    )
    p.add_argument(
        "--quantization",
        default=getenv("VLLM_QUANTIZATION"),
        help="Optional, e.g. awq, gptq, bitsandbytes, fp8 depending on model/support.",
    )
    p.add_argument(
        "--download-dir",
        default=getenv("HF_HOME", "/scratch/jeisner1/models/hf"),
    )
    p.add_argument(
        "--startup-timeout-s",
        type=int,
        default=int(getenv("STARTUP_TIMEOUT_S", "1200")),
    )
    p.add_argument(
        "--run-dir",
        default=getenv("RUN_DIR"),
        help="Directory for all logs and generated config for this run. "
             "Created automatically if not set (timestamped subdir under _logs/).",
    )
    p.add_argument(
        "--max-num-seqs",
        default=getenv("VLLM_MAX_NUM_SEQS"),
        help="Optional memory limiter. Example: 16.",
    )
    p.add_argument(
        "--max-num-batched-tokens",
        default=getenv("VLLM_MAX_NUM_BATCHED_TOKENS"),
        help="Optional memory limiter. Example: 8192.",
    )
    p.add_argument(
        "--enable-auto-tool-choice",
        action=argparse.BooleanOptionalAction,
        default=getenv_bool("VLLM_ENABLE_AUTO_TOOL_CHOICE", True),
        help=(
            "Enable vLLM auto tool choice. Disable with "
            "--no-enable-auto-tool-choice or VLLM_ENABLE_AUTO_TOOL_CHOICE=0."
        ),
    )
    p.add_argument(
        "--tool-call-parser",
        default=getenv("VLLM_TOOL_CALL_PARSER", "auto"),
        help=(
            "vLLM tool-call parser. Use 'auto' to infer from --model, "
            "'none' to disable, or set VLLM_TOOL_CALL_PARSER explicitly."
        ),
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    litellm_master_key = require_env("LITELLM_MASTER_KEY")

    hf_token = getenv("HF_TOKEN") or getenv("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    os.environ.setdefault("HF_HOME", args.download_dir)
    os.environ.setdefault("TRANSFORMERS_CACHE", args.download_dir)
    os.environ.setdefault("HF_HUB_CACHE", str(Path(args.download_dir) / "hub"))

    hostname = socket.gethostname()

    log("Starting combined vLLM + LiteLLM service")
    log(f"Hostname: {hostname}")
    log(f"Model: {args.model}")
    log(f"Served alias: {args.served_alias}")
    log(f"vLLM: http://{args.vllm_host}:{args.vllm_port}/v1")
    log(f"LiteLLM: http://{args.litellm_host}:{args.litellm_port}/v1")
    log(f"HF_HOME: {os.environ.get('HF_HOME')}")
    log(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")

    requested_vllm_port = args.vllm_port
    requested_litellm_port = args.litellm_port

    args.vllm_port = find_free_port(args.vllm_host, args.vllm_port)
    args.litellm_port = find_free_port(args.litellm_host, args.litellm_port)

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        run_dir = (
            Path.cwd() / "_logs" / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.served_alias}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    vllm_log_path = run_dir / "vllm.log"
    litellm_log_path = run_dir / "litellm.log"
    litellm_config_path = run_dir / "litellm_config.yaml"

    if args.vllm_port != requested_vllm_port:
        log(
            f"Requested vLLM port {requested_vllm_port} is in use on "
            f"{args.vllm_host}; using {args.vllm_port} instead."
        )

    if args.litellm_port != requested_litellm_port:
        log(
            f"Requested LiteLLM port {requested_litellm_port} is in use on "
            f"{args.litellm_host}; using {args.litellm_port} instead."
        )

    tool_call_parser = resolve_tool_call_parser(args.model, args.tool_call_parser)
    if tool_call_parser:
        log(f"vLLM tool-call parser: {tool_call_parser}")
        if args.enable_auto_tool_choice:
            log("vLLM auto tool choice: enabled")
        else:
            log("vLLM auto tool choice: disabled")
    elif args.enable_auto_tool_choice:
        log(
            "WARNING: could not infer a vLLM tool-call parser for this model; "
            "auto tool choice will not be enabled. Set VLLM_TOOL_CALL_PARSER "
            "or pass --tool-call-parser to enable tool calls."
        )
    else:
        log("vLLM tool calling: disabled")

    vllm_cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        args.vllm_host,
        "--port",
        str(args.vllm_port),
        "--served-model-name",
        args.served_alias,
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--dtype",
        args.dtype,
        "--download-dir",
        args.download_dir,
    ]

    if args.max_model_len:
        vllm_cmd += ["--max-model-len", str(args.max_model_len)]

    if args.quantization:
        vllm_cmd += ["--quantization", args.quantization]

    if args.max_num_seqs:
        vllm_cmd += ["--max-num-seqs", str(args.max_num_seqs)]

    if args.max_num_batched_tokens:
        vllm_cmd += ["--max-num-batched-tokens", str(args.max_num_batched_tokens)]

    if tool_call_parser:
        if args.enable_auto_tool_choice:
            vllm_cmd += ["--enable-auto-tool-choice"]
        vllm_cmd += ["--tool-call-parser", tool_call_parser]

    write_litellm_config(
        litellm_config_path,
        served_alias=args.served_alias,
        vllm_base_url=f"http://{args.vllm_host}:{args.vllm_port}/v1",
        litellm_master_key=litellm_master_key,
    )

    vllm_proc = None
    litellm_proc = None

    def handle_signal(signum, frame):
        log(f"Received signal {signum}; shutting down.")
        terminate_process(litellm_proc, "LiteLLM")
        terminate_process(vllm_proc, "vLLM")
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        log("Launching vLLM:")
        log(" ".join(vllm_cmd))
        vllm_log = vllm_log_path.open("w")
        vllm_proc = subprocess.Popen(
            vllm_cmd,
            stdout=vllm_log,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )

        wait_for_http(
            url=f"http://{args.vllm_host}:{args.vllm_port}/v1/models",
            process=vllm_proc,
            name="vLLM",
            log_path=vllm_log_path,
            timeout_s=args.startup_timeout_s,
        )

        litellm_cmd = [
            "litellm",
            "--config",
            str(litellm_config_path),
            "--host",
            args.litellm_host,
            "--port",
            str(args.litellm_port),
        ]

        log("Launching LiteLLM:")
        log(" ".join(litellm_cmd))
        litellm_log = litellm_log_path.open("w")
        litellm_proc = subprocess.Popen(
            litellm_cmd,
            stdout=litellm_log,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )

        wait_for_http(
            url=f"http://{args.litellm_host}:{args.litellm_port}/v1/models",
            process=litellm_proc,
            name="LiteLLM",
            log_path=litellm_log_path,
            timeout_s=180,
            headers={"Authorization": f"Bearer {litellm_master_key}"},
        )

        write_run_info(
            path=run_dir / "run_info.yaml",
            hostname=hostname,
            served_alias=args.served_alias,
            litellm_port=args.litellm_port,
            local_tunnel_port=args.local_tunnel_port,
        )

        print(
            textwrap.dedent(
                f"""

                ============================================================
                Service is ready.

                Compute node:
                  {hostname}

                Start tunnel:
                  ssh -N -L {args.local_tunnel_port}:127.0.0.1:{args.litellm_port} {hostname}

                New terminal:
                export OPENAI_BASE_URL=http://127.0.0.1:{args.local_tunnel_port}/v1
                export OPENAI_API_KEY=$LITELLM_MASTER_KEY
                export MODEL={args.served_alias}

                Logs:
                  vLLM:    {vllm_log_path}
                  LiteLLM: {litellm_log_path}
                ============================================================
                """
            ),
            flush=True,
        )

        while True:
            vllm_rc = vllm_proc.poll()
            litellm_rc = litellm_proc.poll()

            if vllm_rc is not None:
                log(f"ERROR: vLLM exited with code {vllm_rc}.")
                output = tail_file(vllm_log_path)
                if output:
                    print(output, flush=True)
                if looks_like_oom(output):
                    log("Likely model-fit/GPU-memory failure.")
                sys.exit(vllm_rc if vllm_rc != 0 else 1)

            if litellm_rc is not None:
                log(f"ERROR: LiteLLM exited with code {litellm_rc}.")
                output = tail_file(litellm_log_path)
                if output:
                    print(output, flush=True)
                sys.exit(litellm_rc if litellm_rc != 0 else 1)

            time.sleep(5)

    finally:
        terminate_process(litellm_proc, "LiteLLM")
        terminate_process(vllm_proc, "vLLM")


if __name__ == "__main__":
    main()

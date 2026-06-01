#!/usr/bin/env python3
"""Interactive terminal chat client for a running vLLM + LiteLLM server.

Auto-discovers the latest run in _logs/, or accepts an explicit run directory.

Usage:
    python chat.py
    python chat.py --run-dir _logs/2026-06-02_14-15-00_qwen-3-coder-next
    python chat.py --system "You are a concise assistant."
    python chat.py --base-url http://127.0.0.1:8003/v1   # override connection
"""

import argparse
import os
import re
import readline  # noqa: F401 — enables arrow keys and input history
import socket
import sys
from pathlib import Path

import yaml
from openai import OpenAI
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

console = Console()
LOGS_DIR = Path("_logs")


# ── Connection discovery ─────────────────────────────────────────────────────


def load_env_file(path: Path) -> dict:
    env = {}
    if not path.exists():
        return env
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, val = line.partition("=")
            env[key.strip()] = val.strip().strip('"').strip("'")
    return env


def find_latest_run_dir() -> Path:
    if not LOGS_DIR.exists():
        console.print("[bold red]ERROR:[/bold red] No _logs/ directory found.")
        sys.exit(1)
    dirs = sorted(d for d in LOGS_DIR.iterdir() if d.is_dir())
    if not dirs:
        console.print("[bold red]ERROR:[/bold red] No run directories found in _logs/.")
        sys.exit(1)
    return dirs[-1]


def load_run_info(run_dir: Path) -> dict:
    path = run_dir / "run_info.yaml"
    if not path.exists():
        console.print(
            f"[bold red]ERROR:[/bold red] No run_info.yaml in [dim]{run_dir}[/dim].\n"
            "The server may still be starting up, or this run predates chat.py support."
        )
        sys.exit(1)
    with path.open() as f:
        return yaml.safe_load(f)


# ── Response rendering ───────────────────────────────────────────────────────


def render_response(text: str):
    """
    Render the assistant response.

    Thinking blocks (<think>...</think>) are shown in a dim panel.
    The remainder is rendered as Markdown.
    """
    parts = re.split(r"(<think>.*?</think>)", text, flags=re.DOTALL)
    renderables = []
    for part in parts:
        if part.startswith("<think>") and part.endswith("</think>"):
            thinking = part[7:-8].strip()
            if thinking:
                renderables.append(
                    Panel(
                        Text(thinking, style="dim italic"),
                        title="[dim]thinking[/dim]",
                        border_style="dim",
                        padding=(0, 1),
                    )
                )
        elif part.strip():
            renderables.append(Markdown(part.strip()))
    return Group(*renderables) if renderables else Text("")


def stream_response(client: OpenAI, model: str, messages: list) -> str:
    """Stream one assistant turn. Returns the full response text."""
    buffer = ""
    console.print()
    with Live(console=console, auto_refresh=True, refresh_per_second=15) as live:
        for chunk in client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        ):
            buffer += chunk.choices[0].delta.content or ""
            live.update(Text(buffer, style="bright_green"))

        # Final update: replace raw text with formatted render
        live.update(render_response(buffer))

    console.print()
    return buffer


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(
        description="Chat with a running vLLM + LiteLLM server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--run-dir",
        help="Specific run directory to connect to (default: latest in _logs/).",
    )
    p.add_argument(
        "--base-url",
        help="Override the LiteLLM base URL (e.g. http://127.0.0.1:8003/v1).",
    )
    p.add_argument(
        "--system",
        help="System prompt for the conversation.",
        default="",
    )
    args = p.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else find_latest_run_dir()
    run_info = load_run_info(run_dir)

    served_alias = run_info["served_alias"]
    litellm_port = run_info["litellm_port"]
    local_tunnel_port = run_info["local_tunnel_port"]
    server_hostname = run_info["hostname"]

    # Connect directly if on the server node; otherwise expect the SSH tunnel.
    if args.base_url:
        base_url = args.base_url
    elif socket.gethostname() == server_hostname:
        base_url = f"http://127.0.0.1:{litellm_port}/v1"
    else:
        base_url = f"http://127.0.0.1:{local_tunnel_port}/v1"

    file_env = load_env_file(Path(".env"))
    api_key = os.environ.get("LITELLM_MASTER_KEY") or file_env.get("LITELLM_MASTER_KEY")
    if not api_key:
        console.print(
            "[bold red]ERROR:[/bold red] LITELLM_MASTER_KEY not set in environment or .env"
        )
        sys.exit(1)

    client = OpenAI(base_url=base_url, api_key=api_key)

    # Header
    console.print(Rule(f"[bold cyan]Chat — {served_alias}[/bold cyan]"))
    console.print(f"  Endpoint : [dim]{base_url}[/dim]")
    console.print(f"  Run dir  : [dim]{run_dir}[/dim]")
    if socket.gethostname() != server_hostname:
        console.print(
            f"  [yellow]Tunnel[/yellow]   : "
            f"[dim]ssh -N -L {local_tunnel_port}:127.0.0.1:{litellm_port} {server_hostname}[/dim]"
        )
    console.print(
        "  [dim]/clear[/dim] reset history · [dim]/exit[/dim] quit · Ctrl-D quit"
    )
    console.print(Rule())

    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    while True:
        try:
            user_input = input("\033[1;36mYou:\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Exiting.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
            console.print("[dim]Exiting.[/dim]")
            break

        if user_input.lower() == "/clear":
            messages = [m for m in messages if m["role"] == "system"]
            console.print("[dim]Conversation cleared.[/dim]")
            continue

        messages.append({"role": "user", "content": user_input})
        console.print("[bold bright_green]Assistant:[/bold bright_green]", end="")

        try:
            response_text = stream_response(client, served_alias, messages)
            messages.append({"role": "assistant", "content": response_text})
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted — response not saved to history.[/dim]")
        except Exception as e:
            console.print(f"\n[bold red]ERROR:[/bold red] {e}")


if __name__ == "__main__":
    main()

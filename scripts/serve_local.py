"""Launch llama-server with the exported GGUF model (built-in Web UI + API).

Auto-discovers ``*.gguf`` under ``outputs/gguf/`` (preferring ``Q4_K_M`` over
unquantized intermediates) unless ``--model`` is provided explicitly.

Usage
-----
  python3 scripts/serve_local.py
  python3 scripts/serve_local.py --port 8081 --model outputs/gguf/my-model.gguf
  python3 scripts/serve_local.py --dry-run

Sampling defaults follow Qwen3's non-thinking recommendation (temp 0.7, top_p 0.8,
top_k 20, min_p 0.0) instead of llama.cpp's own defaults (0.80 / 0.95 / 40 / 0.05).
The ``--jinja`` flag alone is enough to use the chat template stored in the GGUF;
avoid ``--chat-template`` unless you must override it.

Only the Python standard library is needed.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GGUF_DIR = ROOT / "outputs" / "gguf"
UNQUANTIZED_SUFFIXES = ("-f16.gguf", "-bf16.gguf", "-f32.gguf")


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num_bytes} B"


def discover_gguf(gguf_dir: Path) -> Path:
    if not gguf_dir.is_dir():
        raise FileNotFoundError(
            f"GGUF directory not found: {gguf_dir}\n"
            "Run `python3 scripts/convert_to_gguf.py` first, or pass --model <path>."
        )

    all_files = sorted(gguf_dir.rglob("*.gguf"))
    if not all_files:
        raise FileNotFoundError(
            f"No .gguf files found under {gguf_dir}.\n"
            "Run `python3 scripts/convert_to_gguf.py` first, or pass --model <path>."
        )

    quantized = [p for p in all_files if not p.name.lower().endswith(UNQUANTIZED_SUFFIXES)]
    pool = quantized or all_files
    if len(pool) == 1:
        return pool[0]

    q4km = [p for p in pool if "q4_k_m" in p.name.lower()]
    if len(q4km) == 1:
        return q4km[0]

    listing = "\n".join(f"  - {p}" for p in all_files)
    raise FileNotFoundError(
        f"Multiple .gguf files found under {gguf_dir}; pass --model explicitly:\n{listing}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the exported GGUF model locally with llama-server."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=f"Path to a .gguf file (default: auto-discover inside {DEFAULT_GGUF_DIR.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to listen on (default: 8080).",
    )
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=1024,
        help="Context window size matching MAX_SEQ_LENGTH (default: 1024).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of server slots (default: 1). --ctx-size is shared across slots.",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.7,
        help="Request temperature default (Qwen3 non-thinking: 0.7; llama.cpp default 0.80).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="Request top-p default (Qwen3 non-thinking: 0.8; llama.cpp default 0.95).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Request top-k default (Qwen3 non-thinking: 20; llama.cpp default 40).",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="Request min-p default (Qwen3 non-thinking: 0.0; llama.cpp default 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="RNG seed for reproducible demos (default: 3407, the training seed).",
    )
    parser.add_argument(
        "--gpu-layers",
        default=None,
        help="Optional value for llama-server --gpu-layers (e.g. 0 for CPU-only, 99/auto for GPU).",
    )
    parser.add_argument(
        "--chat-template",
        default=None,
        help="Optional chat template override passed to llama-server (e.g. chatml).",
    )
    parser.add_argument(
        "--no-jinja",
        action="store_true",
        help="Disable Jinja chat template processing (passes --no-jinja instead of --jinja).",
    )
    parser.add_argument(
        "--server",
        default=None,
        help="Path to llama-server binary (default: lookup on PATH).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the llama-server command without starting it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        model_path = (
            args.model.expanduser().resolve()
            if args.model is not None
            else discover_gguf(DEFAULT_GGUF_DIR)
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not model_path.is_file() and not args.dry_run:
        print(f"Error: GGUF file not found: {model_path}", file=sys.stderr)
        return 1

    server_bin = args.server or shutil.which("llama-server")
    if not server_bin:
        if args.dry_run:
            server_bin = "llama-server"
        else:
            print(
                "Error: `llama-server` not found on PATH.\n"
                "Install llama.cpp first (macOS: `brew install llama.cpp`) or pass --server <path>.",
                file=sys.stderr,
            )
            return 1

    cmd = [
        server_bin,
        "--model",
        str(model_path),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--ctx-size",
        str(args.ctx_size),
        "--parallel",
        str(args.parallel),
        "--no-jinja" if args.no_jinja else "--jinja",
        "--temp",
        str(args.temp),
        "--top-p",
        str(args.top_p),
        "--top-k",
        str(args.top_k),
        "--min-p",
        str(args.min_p),
        "--seed",
        str(args.seed),
    ]
    if args.gpu_layers is not None:
        cmd.extend(["--gpu-layers", str(args.gpu_layers)])
    if args.chat_template is not None:
        cmd.extend(["--chat-template", args.chat_template])

    size_note = f" ({format_bytes(model_path.stat().st_size)})" if model_path.is_file() else ""
    print(f"model    : {model_path}{size_note}")
    print(f"web ui   : http://{args.host}:{args.port}")
    print(f"api base : http://{args.host}:{args.port}/v1")
    print(f"$ {shlex.join(cmd)}")

    if args.dry_run:
        return 0

    try:
        proc = subprocess.run(cmd, check=False)
        return proc.returncode
    except KeyboardInterrupt:
        print("\nServer stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

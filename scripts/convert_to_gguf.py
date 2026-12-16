"""Convert a merged Hugging Face model directory to a quantized GGUF file.

Wraps llama.cpp's ``convert_hf_to_gguf.py`` and ``llama-quantize`` as a
cross-platform fallback after Unsloth's GGUF export failed on native Windows
(see ``results/README.md``).

Pipeline
--------
outputs/merged_16bit/
    -> convert_hf_to_gguf.py  -> outputs/gguf/<name>-<outtype>.gguf
    -> llama-quantize         -> outputs/gguf/<name>-<QUANT>.gguf

Usage
-----
  python3 scripts/convert_to_gguf.py --check
  python3 scripts/convert_to_gguf.py
  python3 scripts/convert_to_gguf.py --input outputs/merged_16bit --quant Q4_K_M

Only the Python standard library is required to run this wrapper. The
underlying ``convert_hf_to_gguf.py`` script needs: gguf, numpy, safetensors,
torch, and transformers (see ``docs/DEPLOYMENT.md``).
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "outputs" / "merged_16bit"
DEFAULT_OUT_DIR = ROOT / "outputs" / "gguf"
DEFAULT_NAME = "qwen3-1.7b-slang-baku"
DEFAULT_OUTTYPE = "f16"
DEFAULT_QUANT = "Q4_K_M"
CONVERTER_MODULES = ("gguf", "numpy", "safetensors", "torch", "transformers")


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num_bytes} B"


def dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def missing_modules(python_bin: str) -> list[str]:
    probe = (
        "import importlib.util, json, sys; "
        "mods = sys.argv[1:]; "
        "print(json.dumps([m for m in mods if importlib.util.find_spec(m) is None]))"
    )
    proc = subprocess.run(
        [python_bin, "-c", probe, *CONVERTER_MODULES],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return list(CONVERTER_MODULES)
    import json

    return json.loads(proc.stdout)


def pick_converter_python(explicit: str | None) -> str:
    if explicit:
        return explicit
    candidates = [
        ROOT / ".venv" / "bin" / "python",
        ROOT / ".venv" / "Scripts" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            if not missing_modules(str(candidate)):
                return str(candidate)
    return sys.executable


def find_tool(explicit: str | None, name: str) -> str | None:
    if explicit:
        path = Path(explicit).expanduser()
        return str(path) if path.is_file() else shutil.which(explicit)
    return shutil.which(name)


def run_step(cmd: list[str], dry_run: bool) -> float:
    print(f"$ {shlex.join(cmd)}")
    if dry_run:
        return 0.0
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    return time.perf_counter() - start


def check_environment(
    converter: str | None,
    quantizer: str | None,
    python_bin: str,
    input_dir: Path,
    need_quantize: bool,
) -> int:
    missing = missing_modules(python_bin)
    print(f"python    : {python_bin}")
    print(f"converter : {converter or 'NOT FOUND (install llama.cpp)'}")
    if need_quantize:
        print(f"quantizer : {quantizer or 'NOT FOUND (install llama.cpp)'}")
    print(f"modules   : {'OK' if not missing else 'missing: ' + ', '.join(missing)}")
    if input_dir.is_dir():
        has_config = (input_dir / "config.json").is_file()
        status = "OK" if has_config else "missing config.json"
        print(f"input dir : {input_dir} ({status}, {format_bytes(dir_size(input_dir))})")
    else:
        print(f"input dir : {input_dir} (not present yet)")

    ok = bool(converter) and (bool(quantizer) or not need_quantize) and not missing
    if missing:
        print(
            "\nInstall the missing converter dependencies (see docs/DEPLOYMENT.md), e.g.:\n"
            f"  {python_bin} -m pip install {' '.join(missing)}"
        )
    if not converter or (need_quantize and not quantizer):
        print("\nInstall llama.cpp first (macOS: `brew install llama.cpp`).")
    return 0 if ok else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert outputs/merged_16bit into a quantized GGUF model via llama.cpp."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Merged Hugging Face model directory (default: {DEFAULT_INPUT.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for exported GGUF files (default: {DEFAULT_OUT_DIR.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help=f"Base filename prefix without extension (default: {DEFAULT_NAME}).",
    )
    parser.add_argument(
        "--outtype",
        choices=("f16", "bf16", "f32"),
        default=DEFAULT_OUTTYPE,
        help=f"Intermediate unquantized GGUF dtype (default: {DEFAULT_OUTTYPE}).",
    )
    parser.add_argument(
        "--quant",
        default=DEFAULT_QUANT,
        help=f"llama-quantize target type, or NONE to skip quantization (default: {DEFAULT_QUANT}).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional thread count passed to llama-quantize.",
    )
    parser.add_argument(
        "--keep-unquantized",
        action="store_true",
        help="Keep the intermediate f16/bf16/f32 GGUF after quantization succeeds.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output GGUF files.",
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Python interpreter used to run convert_hf_to_gguf.py (auto-detects .venv).",
    )
    parser.add_argument(
        "--converter",
        default=None,
        help="Path to convert_hf_to_gguf.py (default: lookup on PATH).",
    )
    parser.add_argument(
        "--quantizer",
        default=None,
        help="Path to llama-quantize (default: lookup on PATH).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify llama.cpp binaries and Python dependencies, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the conversion commands without running them.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    quant = args.quant.upper()
    need_quantize = quant != "NONE"

    input_dir = args.input.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    converter = find_tool(args.converter, "convert_hf_to_gguf.py")
    quantizer = find_tool(args.quantizer, "llama-quantize")
    python_bin = pick_converter_python(args.python)

    if args.check:
        return check_environment(converter, quantizer, python_bin, input_dir, need_quantize)

    if not args.dry_run:
        if not input_dir.is_dir() or not (input_dir / "config.json").is_file():
            print(
                f"Error: merged Hugging Face model not found at {input_dir}\n"
                "Place the exported `merged_16bit` directory (containing config.json and "
                "safetensors weights) there, or pass --input <dir>.",
                file=sys.stderr,
            )
            return 1
        if check_environment(converter, quantizer, python_bin, input_dir, need_quantize) != 0:
            return 1
        print()

    raw_gguf = out_dir / f"{args.name}-{args.outtype}.gguf"
    final_gguf = out_dir / f"{args.name}-{quant}.gguf" if need_quantize else raw_gguf

    if final_gguf.exists() and not args.force and not args.dry_run:
        print(
            f"Error: {final_gguf} already exists. Pass --force to overwrite.",
            file=sys.stderr,
        )
        return 1

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    converter_cmd = converter or "convert_hf_to_gguf.py"
    quantizer_cmd = quantizer or "llama-quantize"

    convert_cmd = [
        python_bin,
        converter_cmd,
        str(input_dir),
        "--outtype",
        args.outtype,
        "--outfile",
        str(raw_gguf),
    ]
    if raw_gguf.exists() and not args.force and need_quantize and not args.dry_run:
        print(f"Reusing existing intermediate file: {raw_gguf}")
        t_convert = 0.0
    else:
        t_convert = run_step(convert_cmd, args.dry_run)

    t_quant = 0.0
    if need_quantize:
        quant_cmd = [quantizer_cmd, str(raw_gguf), str(final_gguf), quant]
        if args.threads is not None:
            quant_cmd.append(str(args.threads))
        t_quant = run_step(quant_cmd, args.dry_run)

        if not args.keep_unquantized and not args.dry_run and raw_gguf.exists():
            raw_size = raw_gguf.stat().st_size
            raw_gguf.unlink()
            print(f"Removed intermediate {raw_gguf.name} ({format_bytes(raw_size)}).")

    if args.dry_run:
        return 0

    print("\nConversion complete:")
    print(f"  input  : {input_dir} ({format_bytes(dir_size(input_dir))})")
    print(f"  output : {final_gguf} ({format_bytes(final_gguf.stat().st_size)})")
    print(f"  time   : convert {t_convert:.1f}s | quantize {t_quant:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"Command failed with exit code {exc.returncode}.", file=sys.stderr)
        raise SystemExit(exc.returncode)

"""Evaluate a locally served model over its OpenAI-compatible chat API.

Works with ``llama-server`` (``http://127.0.0.1:8080/v1``), Ollama
(``http://127.0.0.1:11434/v1``), and LM Studio (``http://127.0.0.1:1234/v1``).

Default mode runs the 6 held-out prompts from ``results/before.json``, compares
outputs against ``results/before.json`` and ``results/after.json``, checks for
``<think>`` leakage (in either ``content`` or ``reasoning_content``), and logs
latency and throughput. Pass ``--full-test`` to evaluate ``data/test.jsonl``
(364 held-out rows) for QA analysis.

Usage
-----
  python3 scripts/eval_deployment.py
  python3 scripts/eval_deployment.py --base-url http://127.0.0.1:11434/v1 --model qwen3-slang-baku
  python3 scripts/eval_deployment.py --full-test --limit 20
  python3 scripts/eval_deployment.py --full-test --temperature 0 --output results/gguf_test_predictions.json

Only the Python standard library is needed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BEFORE = ROOT / "results" / "before.json"
DEFAULT_AFTER = ROOT / "results" / "after.json"
DEFAULT_TEST = ROOT / "data" / "test.jsonl"
DEFAULT_OUT_SMALL = ROOT / "results" / "gguf_eval.json"
DEFAULT_OUT_FULL = ROOT / "results" / "gguf_test_predictions.json"


def load_small_prompts(before_path: Path, after_path: Path) -> list[dict[str, Any]]:
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8")) if after_path.is_file() else {}
    items = []
    for prompt, before_text in before.items():
        items.append(
            {
                "prompt": prompt,
                "before": before_text,
                "after_fp_nb": after.get(prompt),
                "reference": None,
                "source": "held_out_sample",
            }
        )
    return items


def load_full_test(test_path: Path) -> list[dict[str, Any]]:
    items = []
    for line in test_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            {
                "prompt": row["messages"][0]["content"],
                "before": None,
                "after_fp_nb": None,
                "reference": row["messages"][1]["content"],
                "source": row.get("source", "unknown"),
            }
        )
    return items


def call_chat_api(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_text = resp.read().decode("utf-8", errors="replace")
    latency_s = time.perf_counter() - start
    try:
        body = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        preview = raw_text[:200] if raw_text else "<empty body>"
        raise ValueError(
            f"Non-JSON response from {url} (is another service listening on this port?): {preview}"
        ) from exc

    choice = body["choices"][0]
    message = choice.get("message", {})
    content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning_content") or "").strip()
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}

    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = timings.get("predicted_n")

    tokens_per_sec = timings.get("predicted_per_second")
    if tokens_per_sec is None and completion_tokens is not None and latency_s > 0:
        tokens_per_sec = completion_tokens / latency_s

    think_leaked = ("<think>" in content.lower()) or bool(reasoning)
    return {
        "output": content,
        "reasoning_content": reasoning or None,
        "think_leaked": think_leaked,
        "finish_reason": choice.get("finish_reason"),
        "latency_s": round(latency_s, 4),
        "completion_tokens": completion_tokens,
        "tokens_per_sec": round(float(tokens_per_sec), 2) if tokens_per_sec is not None else None,
        "response_model": body.get("model"),
    }


def normalize(text: str) -> str:
    return " ".join(text.strip().split())


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [r["latency_s"] for r in records]
    speeds = [r["tokens_per_sec"] for r in records if r["tokens_per_sec"] is not None]
    think_count = sum(1 for r in records if r["think_leaked"])
    empty_count = sum(1 for r in records if not r["output"])

    summary: dict[str, Any] = {
        "count": len(records),
        "think_leak_count": think_count,
        "empty_output_count": empty_count,
        "latency_s_mean": round(statistics.mean(latencies), 4) if latencies else None,
        "latency_s_median": round(statistics.median(latencies), 4) if latencies else None,
        "tokens_per_sec_mean": round(statistics.mean(speeds), 2) if speeds else None,
        "tokens_per_sec_median": round(statistics.median(speeds), 2) if speeds else None,
    }

    with_ref = [r for r in records if r.get("reference") is not None]
    if with_ref:
        exact = sum(1 for r in with_ref if normalize(r["output"]) == normalize(r["reference"]))
        exact_ci = sum(
            1
            for r in with_ref
            if normalize(r["output"]).lower() == normalize(r["reference"]).lower()
        )
        summary["exact_match"] = exact
        summary["exact_match_rate"] = round(exact / len(with_ref), 4)
        summary["exact_match_case_insensitive"] = exact_ci
        summary["exact_match_case_insensitive_rate"] = round(exact_ci / len(with_ref), 4)

    return summary


def short_input(prompt: str) -> str:
    return prompt.split("\n", 1)[1] if "\n" in prompt else prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run slang -> formal evaluation against a local OpenAI-compatible LLM server."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible API base URL (default: http://127.0.0.1:8080/v1).",
    )
    parser.add_argument(
        "--model",
        default="local-model",
        help="Model name sent in the request (for Ollama, e.g. qwen3-slang-baku).",
    )
    parser.add_argument(
        "--full-test",
        action="store_true",
        help="Evaluate data/test.jsonl instead of the 6 held-out prompts in results/before.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of prompts to evaluate.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max completion tokens per prompt (default: 256).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7; use 0 for greedy decoding).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="Nucleus sampling top_p (default: 0.8).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write JSON results (default: results/gguf_eval.json or results/gguf_test_predictions.json).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print results without writing a JSON file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.full_test:
        if not DEFAULT_TEST.is_file():
            print(f"Error: test dataset not found at {DEFAULT_TEST}", file=sys.stderr)
            return 1
        items = load_full_test(DEFAULT_TEST)
        out_path = args.output or DEFAULT_OUT_FULL
    else:
        if not DEFAULT_BEFORE.is_file():
            print(f"Error: baseline file not found at {DEFAULT_BEFORE}", file=sys.stderr)
            return 1
        items = load_small_prompts(DEFAULT_BEFORE, DEFAULT_AFTER)
        out_path = args.output or DEFAULT_OUT_SMALL

    if args.limit is not None:
        if args.limit <= 0:
            print("Error: --limit must be a positive integer.", file=sys.stderr)
            return 1
        items = items[: args.limit]

    print(f"endpoint : {args.base_url.rstrip('/')}/chat/completions")
    print(f"model    : {args.model}")
    print(f"prompts  : {len(items)} ({'full-test' if args.full_test else '6-prompt sample'})")
    print(f"sampling : temperature={args.temperature}, top_p={args.top_p}, max_tokens={args.max_tokens}\n")

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        try:
            res = call_chat_api(
                base_url=args.base_url,
                model=args.model,
                prompt=item["prompt"],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                timeout=args.timeout,
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            print(f"HTTP {exc.code} on prompt {idx}: {detail}", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(f"Error on prompt {idx}: {exc}", file=sys.stderr)
            return 1
        except (urllib.error.URLError, TimeoutError) as exc:
            print(
                f"Error reaching {args.base_url}: {exc}\n"
                "Start the server first (`python3 scripts/serve_local.py` or `ollama serve`).",
                file=sys.stderr,
            )
            return 1

        record = {
            "index": idx,
            "source": item["source"],
            "prompt": item["prompt"],
            "input": short_input(item["prompt"]),
            **res,
        }
        if item["reference"] is not None:
            record["reference"] = item["reference"]
        if item["after_fp_nb"] is not None:
            record["notebook_after"] = item["after_fp_nb"]
        records.append(record)

        flag = " [THINK LEAK]" if res["think_leaked"] else ""
        tps = f", {res['tokens_per_sec']:.1f} tok/s" if res["tokens_per_sec"] is not None else ""
        if not args.full_test:
            print(f"[{idx}/{len(items)}] IN   : {record['input']}")
            print(f"        GGUF : {record['output']}{flag} ({res['latency_s']:.2f}s{tps})")
            if item["after_fp_nb"] is not None:
                print(f"        NB   : {item['after_fp_nb'].strip()}")
            print()
        elif idx == 1 or idx % 25 == 0 or idx == len(items):
            print(f"[{idx}/{len(items)}] {res['latency_s']:.2f}s{tps}{flag}")

    summary = summarize(records)
    print("Summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.no_save:
        out_path = out_path.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "base_url": args.base_url,
            "model": args.model,
            "mode": "full_test" if args.full_test else "sample",
            "sampling": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
            },
            "summary": summary,
            "records": records,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

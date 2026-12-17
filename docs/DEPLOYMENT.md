# Local Deployment & GGUF Conversion Guide

Convert the fine-tuned **Qwen3-1.7B** (Indonesian slang → formal Indonesian) model into a
quantized **GGUF (`Q4_K_M`)** file and serve it locally with `llama.cpp`, **Ollama**, or
**LM Studio**.

Owner: Dafa (Deployment & Integration Specialist).

> **Why this guide exists:** Unsloth's `save_pretrained_gguf` step failed on native Windows
> during the first training run (prebuilt `llama.cpp` zip path too long, and fallback build
> could not install OpenSSL via `winget` — see [`results/README.md`](../results/README.md)).
> Converting `outputs/merged_16bit/` directly with `llama.cpp` avoids that issue and does
> **not** require a CUDA GPU.

## Pipeline

```text
outputs/merged_16bit/        (Hugging Face 16-bit weights from training, gitignored)
        │
        ▼  convert_hf_to_gguf.py (--outtype f16)
outputs/gguf/qwen3-1.7b-slang-baku-f16.gguf
        │
        ▼  llama-quantize (Q4_K_M)
outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf
        │
        ├──► llama-server    (built-in Web UI at http://127.0.0.1:8080 + /v1 API)
        ├──► llama-cli       (one-shot or interactive CLI)
        ├──► Ollama          (via deploy/Modelfile)
        └──► LM Studio       (GUI import)
```

All wrapper scripts under `scripts/` use the **Python standard library only**, so they do
not modify `pyproject.toml` or `uv.lock`.

## Prerequisites

### macOS (Apple Silicon / Intel)

> Training stays on Linux/Windows with an NVIDIA CUDA GPU (`unsloth` requires CUDA).
> macOS handles GGUF conversion, quantization, serving, and benchmarking natively (with
> Metal acceleration on Apple Silicon).

```bash
brew install llama.cpp
```

Optional runtime (if testing Ollama alongside `llama-server`):

```bash
brew install ollama
```

### Linux / Windows WSL2

Install or build `llama.cpp` so `convert_hf_to_gguf.py`, `llama-quantize`, `llama-server`,
`llama-cli`, and `llama-bench` are on `PATH` (or pass `--converter` / `--quantizer` /
`--server` explicitly).

### Python dependencies for `convert_hf_to_gguf.py`

`convert_hf_to_gguf.py` requires `gguf`, `numpy`, `safetensors`, `torch`, and
`transformers`. Check what is already available before creating a new environment:

```bash
python3 scripts/convert_to_gguf.py --check
```

If any package is missing, install it into an isolated `.venv` (already gitignored) so you
do not touch your global Python or `uv.lock`:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install gguf
python3 scripts/convert_to_gguf.py --check
```

If your system Python does not already have `torch`/`transformers`, omit
`--system-site-packages` and install all five packages (`gguf numpy safetensors torch transformers`).

## 1. Place the merged 16-bit model

Copy the `merged_16bit` directory exported by section 9 of
[`notebooks/finetune_qwen3_1.7b.ipynb`](../notebooks/finetune_qwen3_1.7b.ipynb) into:

```text
outputs/merged_16bit/
```

It should contain `config.json`, `tokenizer.json` / `tokenizer_config.json`, and
`*.safetensors` weights. `outputs/` is gitignored — do not commit weights.

## 2. Convert and quantize to GGUF (`Q4_K_M`)

Run the wrapper script:

```bash
python3 scripts/convert_to_gguf.py
```

By default this writes `outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf` and removes the
intermediate `f16` file once quantization finishes. Pass `--keep-unquantized` to retain the
`f16` GGUF, or `--dry-run` to preview the exact commands.

Equivalent manual commands:

```bash
convert_hf_to_gguf.py outputs/merged_16bit \
  --outtype f16 \
  --outfile outputs/gguf/qwen3-1.7b-slang-baku-f16.gguf

llama-quantize \
  outputs/gguf/qwen3-1.7b-slang-baku-f16.gguf \
  outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf \
  Q4_K_M
```

## 3. Serve locally with `llama.cpp`

Start `llama-server` (includes a built-in Web UI and an OpenAI-compatible API):

```bash
python3 scripts/serve_local.py
```

Then open **`http://127.0.0.1:8080`** in your browser.

Or run a quick one-shot test with `llama-cli`:

```bash
llama-cli -m outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf --jinja \
  -p "Ubah kalimat berikut ke Bahasa Indonesia baku:
gw setuju bgt sama pendapat lo"
```

### Prompt format

The model was trained with an instruction line followed by a newline and the informal
sentence (see `INSTRUCTIONS` in [`scripts/prepare_dataset.py`](../scripts/prepare_dataset.py)).
When testing manually in the Web UI or CLI, include one of the training prefixes, e.g.:

```text
Ubah kalimat berikut ke Bahasa Indonesia baku:
gw setuju bgt sama pendapat lo
```

Expected behavior: a single formal Indonesian sentence, with **no** `<think>` block.

### Apple Silicon (M4 / 24 GB) tuning

Measured on the team's Apple M4 (24 GiB unified memory, macOS 27.3, llama.cpp build 7830,
`Metal,BLAS`): `llama-bench` `pp512` **869.80 t/s**, `tg128` **69.97 t/s**; `llama-server`
decode **73.97 mean / 74.11 median tok/s** on the 6 held-out prompts — see
[`results/deployment.md`](../results/deployment.md). Decode is memory-bandwidth bound, so
`tok/s ≈ achieved bandwidth (≈77 GB/s, ~64% of the M4's 120 GB/s) ÷ model size in GB`.

Most defaults are already right on a Mac — change nothing:

| Setting | Why the default is fine |
|---|---|
| Metal / GPU offload | Metal is on by default on macOS and a ~1 GB model is fully offloaded automatically; `--gpu-layers 99` is belt-and-braces |
| Flash attention | `-fa auto` already resolves to enabled (the recorded server log reports "Flash Attention enabled") |
| `--threads` | Defaults to the performance cores (`hw.perflevel0.physicalcpu` = 4 on a base M4). **Do not** pass `-t 10` — oversubscribing the efficiency cores is slower |
| KV cache type | At `--ctx-size 1024` the f16 cache is ~112 MiB. Quantizing it (`-ctk q8_0 -ctv q8_0`) buys nothing measurable and costs a little quality — only consider it at ctx ≥ 8k |

What is worth setting explicitly:

- **Keep `Q4_K_M`.** Do not "upgrade" to `Q8_0` just because RAM is abundant: abundance removes
  the capacity limit, not the bandwidth limit, so Q8_0 (~1.8 GB vs 1.10 GB) is roughly
  **1.5–1.8× slower** at 1.7B with no measurable quality gain on this task. For more fidelity
  use `Q6_K`.
- **Sampling**: `--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0`. Qwen3's non-thinking
  recommendation differs from llama.cpp's own defaults (temp 0.80, top_p 0.95, top_k 40,
  min_p 0.05); `scripts/serve_local.py` now passes the Qwen3 values by default.
- **`--parallel 1`**: `--ctx-size` is shared across slots, so `-np 4` would shrink each slot to
  256 tokens.
- **Port**: on the Mac that produced the recorded results, `8080` was taken by Docker, so the
  team used `--port 8081`.
- **Reproducible demos**: `--seed 3407` (the training seed).

Do **not** pass `--chat-template chatml` habitually. `--jinja` already makes llama.cpp use the
chat template stored in the GGUF metadata — the `qwen3-instruct` template saved at export,
which has no `<think>` block. `--chat-template X` *overrides* that and drops template features;
it happens to give the right prompt for this model, but it is the easy way to silently lose the
non-thinking behavior after a re-export. Verify instead:

```bash
curl -s http://127.0.0.1:8081/props | python3 -c "import json,sys; print(json.load(sys.stdin)['chat_template'])"
```

The printed template should contain **no** `<think>` and no `enable_thinking` branch. If it
does, add `--reasoning-budget 0`, or copy `outputs/merged_16bit/chat_template.jinja` and pass
`--chat-template-file`.

## 4. Alternative runtimes (Ollama & LM Studio)

### Ollama

Make sure the Ollama daemon is running (`ollama serve` or the Ollama desktop app), then
build the model from [`deploy/Modelfile`](../deploy/Modelfile):

```bash
ollama create qwen3-slang-baku -f deploy/Modelfile
ollama run qwen3-slang-baku "Ubah kalimat berikut ke Bahasa Indonesia baku:
gw setuju bgt sama pendapat lo"
```

`deploy/Modelfile` resolves `FROM` relative to `deploy/` and sets the ChatML template
matching `qwen3-instruct` (no `<think>` block) plus the notebook's sampling parameters
(`temperature 0.7`, `top_p 0.8`, `top_k 20`, `num_ctx 1024`).

### LM Studio

1. Open LM Studio → **My Models** and import `outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf`
   (or copy it into LM Studio's local models folder).
2. Load the model with context length **1024** and the **ChatML** prompt template
   (no thinking block).
3. Test with the prompt format above, or enable LM Studio's local server on port `1234`
   to run the verification script against `http://127.0.0.1:1234/v1`.

## 5. Verify output quality and benchmark speed

With `llama-server` running, run the 6 held-out sample prompts from
[`results/before.json`](../results/before.json) and check for `<think>` leakage:

```bash
python3 scripts/eval_deployment.py
```

To evaluate Ollama instead:

```bash
python3 scripts/eval_deployment.py \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen3-slang-baku \
  --output results/ollama_eval.json
```

To run the full 364-row held-out set in [`data/test.jsonl`](../data/test.jsonl) (useful for
QA evaluation):

```bash
python3 scripts/eval_deployment.py --full-test --temperature 0
```

Measure raw prompt-processing and generation throughput (`tok/s`) with `llama-bench`:

```bash
llama-bench -m outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf -p 512 -n 128
```

## 6. Recording deployment evidence

Commit non-weight artifacts under `results/` (never commit `outputs/`, `*.gguf`, or
`*.safetensors`):

- `results/gguf_eval.json` (and `results/gguf_test_predictions.json` if `--full-test` is run)
- `results/deployment.md` with hardware specs, GGUF file size, `llama-bench` numbers, and
  before/after vs GGUF comparison
- Screenshots of the live `llama-server` Web UI and/or `ollama run` for the tutorial

## Troubleshooting

| Symptom | Fix |
|---|---|
| Unsloth `save_pretrained_gguf` fails on Windows (path too long / OpenSSL install fails) | Skip notebook GGUF export; take `outputs/merged_16bit/` and run `python3 scripts/convert_to_gguf.py` on macOS, Linux, or WSL2. |
| `ModuleNotFoundError: No module named 'gguf'` | Create `.venv` with `python3 -m venv --system-site-packages .venv && .venv/bin/pip install gguf`, then re-run `python3 scripts/convert_to_gguf.py --check`. |
| Model outputs `<think>...</think>` after GGUF export | Check which template the runtime actually loaded: `curl -s http://127.0.0.1:8081/props` should show ChatML with no `<think>` and no `enable_thinking` branch. `--jinja` alone already uses the template stored in the GGUF; only as a temporary override add `--chat-template chatml` or `--reasoning-budget 0`. Also verify `merged_16bit/tokenizer_config.json` kept the `qwen3-instruct` template. |
| Output does not rewrite the sentence or replies conversationally | Include the instruction prefix (`Ubah kalimat berikut ke Bahasa Indonesia baku:\n`) before the slang sentence. |
| `llama-server` not found | Install `llama.cpp` (macOS: `brew install llama.cpp`) or pass `--server /path/to/llama-server`. |
| Port `8080` already in use | Run `python3 scripts/serve_local.py --port 8081` and pass `--base-url http://127.0.0.1:8081/v1` to `eval_deployment.py`. |
| `ollama` reports cannot connect to server | Start the Ollama app or run `ollama serve` in a separate terminal. |
| `Multiple .gguf files found` | Pass `--model outputs/gguf/<filename>.gguf` to `scripts/serve_local.py`. |

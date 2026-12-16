# Setup & Workflow — Linux

Reproduce this project's environment on a Linux machine with an NVIDIA GPU (~6 GB VRAM)
and continue the work.

## Prerequisites

- NVIDIA GPU, working driver (`nvidia-smi` must work), compute capability >= 7.0
- ~15 GB free disk (`.venv` is ~6.3 GB, the base model ~1.4 GB, plus outputs)
- git

## 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

Python is pinned to 3.13 by `.python-version`; `uv` downloads the interpreter on first sync.
You do not need to install Python yourself.

## 2. Clone and sync

```bash
git clone <repo-url>
cd FineTuneLocalLLM
uv sync
```

This creates `.venv` and installs the pinned stack (see `uv.lock`):
`unsloth 2026.12.9`, `torch 2.14.1`, `transformers 5.18.0`, `trl 1.19.0`, `peft 0.22.0`,
`datasets 4.8.5`, `bitsandbytes 0.51.0`, `triton 3.8.0`, `matplotlib`.

`uv` picks the CUDA build of torch for your driver automatically — the machine this was set
up on resolved `torch 2.14.1+cu130`.

## 3. Verify the GPU

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expected: `2.14.1+cu130 13.0 True`.

`torch.version.cuda` must be one of `11.8 / 12.1 / 12.4 / 12.6 / 12.8 / 13.0` — Unsloth
rejects anything else. Note the system CUDA toolkit version does not matter; only the
torch wheel does.

If CUDA is not available: update the NVIDIA driver, then `uv sync --reinstall-package torch`.

## 4. Get the base model (optional)

The notebook downloads it automatically, but pre-downloading is useful on slow connections:

```bash
uv tool install hf
hf download unsloth/Qwen3-1.7B-unsloth-bnb-4bit
```

Cache location: `~/.cache/huggingface/hub/models--unsloth--Qwen3-1.7B-unsloth-bnb-4bit/` (~1.4 GB).
The repo is public, so no token is needed. If `hf` is not found, run `uv tool update-shell`
or use `uvx hf download ...`.

## 5. Run the notebook

```bash
uv run jupyter lab     # open notebooks/finetune_qwen3_1.7b.ipynb
```

**Run the cells in order.** The baseline cell (`## 3. Baseline`) must run *before* LoRA is
attached, otherwise the before/after comparison is meaningless.

## 6. Continue the project

The environment and notebook are ready; **the custom-domain dataset is still unchosen**.

1. Pick the case — a custom domain where the base model performs badly today (the rubric
   grades a visible before/after difference).
2. Build the dataset — schema in `data/README.md`; aim for ~300–1000 clean examples.
   Replace `data/sample_dataset.jsonl` or change `DATA_PATH` in the notebook.
3. Run the notebook end to end.
4. Check the artifacts: `outputs/loss_curve.png`, `outputs/before.json` vs `outputs/after.json`.
5. Export GGUF (notebook section 9) and serve it locally (below).
6. Build a simple demo UI (Streamlit/Gradio) — that is a rubric item.
7. Write the tutorial document with screenshots.

Commit the notebook and dataset-prep code. `outputs/`, `*.gguf`, `*.safetensors` and
`checkpoints/` are already gitignored — do not commit weights.

## 7. Serving the fine-tuned model

`llama.cpp` is installed on this machine (`llama-cli`, `llama-server`, `llama-quantize`,
`llama-bench`):

```bash
# OpenAI-compatible server
llama-server -m outputs/gguf/gguf_gguf/qwen3_finetune_Q4_K_M.gguf --jinja --port 8080

# one-shot CLI
llama-cli -m outputs/gguf/gguf_gguf/qwen3_finetune_Q4_K_M.gguf --jinja -p "I was charged twice..."

# measure speed for the report (do not quote estimates as measurements)
llama-bench -m outputs/gguf/gguf_gguf/qwen3_finetune_Q4_K_M.gguf -p 512 -n 128
```

Check the actual filename under `outputs/gguf/` first — it can differ.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA out of memory | lower `MAX_SEQ_LENGTH` to 512, keep `per_device_train_batch_size = 1`, keep `gradient_checkpointing="unsloth"` |
| `Unsloth cannot find any torch accelerator` | torch is a CPU build or the driver is missing — see step 3 |
| `CUDA = X not supported!` | torch was built for an unsupported CUDA — reinstall torch |
| loss stays 0 / all labels -100 | wrong `instruction_part` / `response_part` for `train_on_responses_only`; the notebook's check cell catches this |
| `KeyError: 'qwen3'` | `transformers` too old — `uv sync` pins 5.18.0 |
| Slow first run | Triton compiles kernels on first use; later runs are faster |

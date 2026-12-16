# Setup & Workflow — Windows

Reproduce this project's environment on a Windows machine with an NVIDIA GPU (~6 GB VRAM)
and continue the work.

> Unsloth works on native Windows, but it relies on `triton-windows` (Triton has no official
> Windows support). If the install or training misbehaves, fall back to **WSL2 + Ubuntu** and
> follow `docs/SETUP_LINUX.md` inside WSL — that is the officially safest path for training.

## Prerequisites

- Windows 10/11, NVIDIA GPU, **up-to-date NVIDIA driver** (`nvidia-smi` must work)
- ~15 GB free disk (`.venv` is several GB, the base model ~1.4 GB, plus outputs)
- [Git for Windows](https://git-scm.com/download/win)

## 1. Install uv

PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

or with winget:

```powershell
winget install --id=astral-sh.uv -e
```

Then reopen the terminal and check `uv --version`.

Python is pinned to 3.13 by `.python-version`; `uv` downloads the interpreter on first sync.
You do not need to install Python yourself.

## 2. Clone and sync

```powershell
git clone <repo-url>
cd FineTuneLocalLLM
uv sync
```

This creates `.venv` and installs the pinned stack (see `uv.lock`):
`unsloth 2026.12.9`, `torch 2.14.1`, `transformers 5.18.0`, `trl 1.19.0`, `peft 0.22.0`,
`datasets 4.8.5`, `bitsandbytes 0.51.0`, `triton-windows`, `matplotlib`.

`uv` picks the CUDA build of torch for your driver automatically — the machine this was set
up on (Linux) resolved `torch 2.14.1+cu130`; Windows may get a different CUDA build.

## 3. Verify the GPU

```powershell
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expected: `2.14.1+cu130 13.0 True`.

If `torch.cuda.is_available()` is `False`, update the NVIDIA driver, then:

```powershell
uv sync --reinstall-package torch
```

### If `uv sync` installs a CPU build (`2.14.1+cpu None False`)

`uv.lock` takes torch from PyPI, and the PyPI wheels for Windows are CPU-only, so on Windows
you may get `2.14.1+cpu`. Install a CUDA build into `.venv` from the PyTorch index instead.
Pick the CUDA version your driver supports — `nvidia-smi` shows the driver version:

| NVIDIA driver | Index |
|---|---|
| 580 or newer | `cu130` |
| 560 – 579 | `cu126` |

```powershell
uv pip install --reinstall-package torch --reinstall-package torchvision `
  "torch==2.14.1" "torchvision==0.29.2" `
  --index-url https://download.pytorch.org/whl/cu126 `
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expected: `2.14.1+cu126 12.6 True`. Verified on an RTX 4050 Laptop GPU (6 GB) with
driver 566.24.

**After this, do not use plain `uv run`** — it re-syncs `.venv` to `uv.lock` and puts the
CPU build back. Use `uv run --no-sync ...` or call `.venv\Scripts\python` directly. Unsloth
then prints `xformers does not load with torch 2.14.1+cu126, using PyTorch attention`;
that is expected and training still works.

## 4. Get the base model (optional)

The notebook downloads it automatically, but pre-downloading is useful on slow connections:

```powershell
uv tool install hf
hf download unsloth/Qwen3-1.7B-unsloth-bnb-4bit
```

Cache location: `%USERPROFILE%\.cache\huggingface\hub\models--unsloth--Qwen3-1.7B-unsloth-bnb-4bit\`
(~1.4 GB). The repo is public, so no token is needed.

## 5. Run the notebook

```powershell
uv run jupyter lab     # open notebooks/finetune_qwen3_1.7b.ipynb
```

If you installed the CUDA build by hand (step 3), use `uv run --no-sync jupyter lab`.

**Run the cells in order.** The baseline cell (`## 3. Baseline`) must run *before* LoRA is
attached, otherwise the before/after comparison is meaningless.

## 6. Windows-specific notes

These are already handled for you — listed so you know why they are there:

- **`dataset_num_proc = 1`** is set in the notebook's `SFTConfig`. On native Windows the
  parallel dataset preprocessing crashes without it. It is harmless on Linux.
- **`use_gradient_checkpointing = "unsloth"`** and `packing = False` are required on small VRAM.
- **Paths** use `pathlib`, not `/`, so the notebook runs unchanged on Windows.
- **Triton**: native Windows uses the `triton-windows` fork. If you hit Triton import or
  compile errors, switch to WSL2 rather than fighting it.
- The first run compiles Triton kernels and is slow; later runs are faster.

## 7. Continue the project

The environment, notebook and dataset are ready. Case: **Indonesian slang → formal Indonesian**
(see `data/README.md`).

1. Case: Indonesian slang → formal Indonesian (decided).
2. Dataset: done — `data/train.jsonl` / `data/test.jsonl`; rebuild with
   `python scripts/prepare_dataset.py` and `python scripts/analyze_dataset.py`.
3. Run the notebook end to end.
4. Check the artifacts: `outputs/loss_curve.png`, `outputs/before.json` vs `outputs/after.json`.
5. Export GGUF (notebook section 9) and run it locally (below).
6. Build a simple demo UI (Streamlit/Gradio) — that is a rubric item.
7. Write the tutorial document with screenshots.

Commit the notebook and dataset-prep code. `outputs/`, `*.gguf`, `*.safetensors` and
`checkpoints/` are already gitignored — do not commit weights.

## 8. Running the fine-tuned model

`llama.cpp` is not installed on Windows by default. Pick one:

- **Ollama** — install it, then import the GGUF with a `Modelfile`
- **LM Studio** — load the GGUF from `outputs/gguf/`
- **llama.cpp Windows release** — download the `llama-server` / `llama-cli` binaries from the
  llama.cpp GitHub releases and run:

  ```powershell
  llama-server.exe -m outputs\gguf\gguf_gguf\qwen3_finetune_Q4_K_M.gguf --jinja --port 8080
  ```

Check the actual filename under `outputs\gguf\` first — it can differ.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `uv` not recognised after install | reopen the terminal (PATH is updated by the installer) |
| CUDA out of memory | lower `MAX_SEQ_LENGTH` to 512, keep `per_device_train_batch_size = 1` |
| `Unsloth cannot find any torch accelerator` | torch is a CPU build or the driver is missing — see step 3 |
| `torch.__version__` shows `+cpu` again after `uv run` | `uv run` re-synced to the lock file — reinstall the CUDA build (step 3) and use `uv run --no-sync` |
| Triton / compiler errors | use WSL2 (see the note at the top) |
| dataloader crash during training | confirm `dataset_num_proc = 1` is still in `SFTConfig` |
| loss stays 0 / all labels -100 | wrong `instruction_part` / `response_part` for `train_on_responses_only` |
| `hf` not recognised | reopen the terminal, or run `uv tool update-shell` / `uvx hf download ...` |

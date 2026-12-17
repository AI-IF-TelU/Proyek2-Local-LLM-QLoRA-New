# Fine-Tuning Local LLM — CAK4KBB3 2026-1 (Proyek 2)

Fine-tuning **Qwen3-1.7B** with **QLoRA** using [Unsloth](https://github.com/unslothai/unsloth),
then deploying locally (GGUF + `llama.cpp`).

> Full requirements and grading rubric: see `[CAK4KBB3 2026-1] Panduan Proyek 2 - Local LLM.md`.

## Specs

| Item | Value |
|---|---|
| Base model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` |
| Method | QLoRA (4-bit NF4) + LoRA adapter (r=16, alpha=32) |
| Chat template | `qwen3-instruct` (no `<think>` block) |
| VRAM | ~3–4 GB (target: 6 GB GPU) |
| Serving | `llama-server` / `llama-cli` with a GGUF `q4_k_m` |

## Repo layout

```
.
├── AGENTS.md                        # agent working guide
├── pyproject.toml / uv.lock         # dependencies (uv, Python 3.13)
├── data/
│   ├── train.jsonl / test.jsonl     # slang → formal Indonesian (2,099 / 364 rows)
│   ├── raw/manual_pairs.tsv         # hand-curated slang pairs
│   ├── analysis/                    # cleaning report, stats, figures
│   └── README.md                    # sources, schema, cleaning steps
├── deploy/
│   └── Modelfile                    # Ollama config (ChatML, no <think>)
├── docs/
│   ├── DEPLOYMENT.md                # GGUF conversion, macOS, Ollama & LM Studio guide
│   ├── SETUP_LINUX.md               # setup + workflow for Linux teammates
│   └── SETUP_WINDOWS.md             # setup + workflow for Windows teammates
├── logs/                            # AI chat logs, one folder per member
│   └── moreno/ davu/ dafa/ ali/
├── scripts/
│   ├── prepare_dataset.py           # build train/test.jsonl from STIF + manual pairs
│   ├── analyze_dataset.py           # data analysis → data/analysis/
│   ├── convert_to_gguf.py           # merged_16bit → Q4_K_M GGUF via llama.cpp
│   ├── serve_local.py               # launch llama-server (Web UI + /v1 API)
│   └── eval_deployment.py           # evaluate local /v1 server + check <think> leaks
├── results/                         # loss curve, training log, before/after outputs
├── notebooks/
│   └── finetune_qwen3_1.7b.ipynb    # main notebook: train → evaluate → GGUF
├── src/finetunelocalllm/            # (from `uv init`, not used yet)
└── outputs/                         # training artifacts (gitignored)
```

## Setup guides

Pick the one that matches your machine — both end with how to continue the project:

- **Tutorial and QA documentation** → [`docs/TUTORIAL.md`](docs/TUTORIAL.md)
- **Linux** → [`docs/SETUP_LINUX.md`](docs/SETUP_LINUX.md)
- **Windows** → [`docs/SETUP_WINDOWS.md`](docs/SETUP_WINDOWS.md)
- **Deployment (macOS / GGUF / Ollama / LM Studio)** → [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)

## Quickstart

```bash
uv sync               # create .venv (Python 3.13) + install dependencies
uv run jupyter lab    # open notebooks/finetune_qwen3_1.7b.ipynb
```

The base model is downloaded to the Hugging Face cache automatically when the notebook runs.

## Team & job desks

| Member | Role (from the brief) | Owns |
|---|---|---|
| **Moreno** — Moreno Cello Rhythm (lead) | Project Lead & Setup | Repo scaffold, uv environment, QLoRA notebook pipeline, Linux/Windows setup guides |
| **Davu** — Adhyatma Chrysostomos Davu | Data Engineer & ML / Fine-Tuning Engineer | Choosing the custom-domain case, collecting, cleaning and formatting the dataset with a brief data analysis (`scripts/`, `data/`); training runs, hyperparameters (LoRA rank/alpha), loss curve and training logs |
| **Dafa** — Maliki Kadafa Tsaqif | Deployment & Integration Specialist | GGUF `q4_k_m` export, local serving with `llama-server` / `llama-cli` (or Ollama / LM Studio), Streamlit/Gradio demo UI |
| **Ali** — Mohamed Ali Ibrahim | Technical Writer & QA Engineer | Before/after output evaluation and functional testing; the final report and the step-by-step tutorial document with screenshots and error handling |

Workflow: **Moreno** sets up the pipeline → **Davu** builds the dataset and trains on it → **Dafa** deploys the
fine-tuned model → **Ali** tests the demo and writes the tutorial. Ali documents each
step as it lands, not only at the end.

Each member keeps their AI chat logs in [`logs/<name>/`](logs/README.md).

## Status

- [x] Environment: uv + Python 3.13, unsloth 2026.12.9, torch 2.14.1+cu130, trl 1.19.0
- [x] QLoRA notebook + before/after evaluation + GGUF export
- [x] Custom-domain dataset: Indonesian slang → formal Indonesian, 2,099 train / 364 test rows (`data/README.md`)
- [x] Training run + loss curve: 3 epochs, loss 2.29 → 0.16, before/after in [`results/`](results/README.md)
- [x] GGUF export: `Q4_K_M` (`1.03 GiB`), verified on `llama-server` & Ollama ([`results/deployment.md`](results/deployment.md))
- [ ] Demo UI (Streamlit/Gradio — pending team confirmation; `llama-server` built-in Web UI already works)
- [x] Tutorial document + screenshots — [tutorial and QA documentation](docs/TUTORIAL.md)

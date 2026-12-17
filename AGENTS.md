# Project Instructions

## What this is

Group project for **CAK4KBB3 2026-1 — Proyek 2: Fine-Tuning Local LLM**.
Goal: fine-tune a local Generative AI model for a custom domain, deploy it locally,
and document the whole process as a replicable step-by-step tutorial.

The single source of truth for requirements is the assignment brief:

- `[CAK4KBB3 2026-1] Panduan Proyek 2 - Local LLM.md` (quote the path — it has spaces and brackets)

Read that file before changing scope. It is written in Indonesian and is the graded contract.

## Current state

`uv` project (Python 3.13) with an Unsloth QLoRA notebook. The 2026-12-16 training run is
recorded in `results/`; the tutorial deliverable is `docs/TUTORIAL.md`.

- Dependencies installed in `.venv`: `unsloth 2026.12.9`, `torch 2.14.1+cu130`
  (`torch.version.cuda == 13.0`, the highest Unsloth accepts), `transformers 5.18.0`,
  `trl 1.19.0`, `datasets 4.8.5`, `bitsandbytes 0.51.0`, `matplotlib 3.11.2`.
- `notebooks/finetune_qwen3_1.7b.ipynb` — baseline → LoRA → training → before/after → GGUF.
- `data/train.jsonl` (2,099) / `data/test.jsonl` (364) — slang → formal Indonesian, built by
  `scripts/prepare_dataset.py` from STIF-Indonesia (MIT) + `data/raw/manual_pairs.tsv`;
  figures and `cleaning_report.json` live in `data/analysis/`.
- `scripts/` — `prepare_dataset.py`, `analyze_dataset.py`, `convert_to_gguf.py`,
  `serve_local.py`, `eval_deployment.py`. Only `analyze_dataset.py` needs `matplotlib`;
  the rest use the standard library.
- `deploy/Modelfile` — Ollama entry point for the exported GGUF.
- `results/` — recorded evidence: `loss_curve.png`, `trainer_state.json`, `before.json` /
  `after.json`, `gguf_eval.json`, `ollama_eval.json`, `deployment.md`, screenshots.
- `docs/` — `TUTORIAL.md` (deliverable), `DEPLOYMENT.md`, `SETUP_LINUX.md`, `SETUP_WINDOWS.md`.
- `logs/<member>/` — per-member AI chat logs; naming rule in `logs/README.md`.
- Recorded run: RTX 4050 Laptop (6 GB), Windows 11 — 789 steps, 25.1 min, 1.87 GB peak VRAM.
  Weights are not committed (`outputs/` is gitignored).
- Remote: `git@github.com:AI-IF-TelU/Proyek2-Local-LLM-QLoRA-New.git` (public). The history is
  iterative — one commit per workflow step — so read `git log` before reshaping it.

### Verified commands

```bash
uv sync                                   # create .venv (Python 3.13) + install deps
uv run jupyter lab                        # run notebooks/finetune_qwen3_1.7b.ipynb
uv run python scripts/prepare_dataset.py  # rebuild data/train.jsonl + data/test.jsonl
uv run python scripts/analyze_dataset.py  # write data/analysis/ (needs matplotlib)
uv run python scripts/convert_to_gguf.py  # outputs/merged_16bit -> Q4_K_M GGUF
uv run python scripts/serve_local.py      # llama-server Web UI + /v1 API (finds the GGUF)
uv run python scripts/eval_deployment.py  # score a local /v1 server, check <think> leaks
ollama create qwen3-slang-baku -f deploy/Modelfile
llama-bench -m outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf -p 512 -n 128
```

`outputs/` is gitignored: the GGUF, the merged 16-bit weights and the notebook's
`before.json` / `after.json` are produced locally. Committed copies of the evidence and the
analysis live in `results/` and `data/analysis/`.

### Verified facts and traps (do not "fix" these)

- TRL 1.19: `SFTConfig(max_length=...)` — `max_seq_length` does **not** exist;
  `SFTTrainer(processing_class=tokenizer)` — `tokenizer=` does **not** exist.
- Unsloth defaults `packing` to **True**; the notebook sets `packing=False` for small VRAM.
- `import unsloth` **before** `trl`/`transformers` so Unsloth's patches apply first.
- `get_chat_template(tokenizer, chat_template="qwen3-instruct")` exists and contains
  **no** `<think>` block; EOS is `<|im_end|>`. Do not add `<think>` to dataset rows.
- Native Windows needs `dataset_num_proc=1` in `SFTConfig` or dataset preprocessing crashes.
- Unsloth's `save_pretrained_gguf` failed on native Windows (prebuilt llama.cpp zip path too
  long). The verified path is: let the notebook save `outputs/merged_16bit/`, then run
  `scripts/convert_to_gguf.py` on macOS, Linux or WSL2. See `docs/DEPLOYMENT.md`.
- Unsloth rejects `torch.version.cuda` outside `11.8 / 12.1 / 12.4 / 12.6 / 12.8 / 13.0`;
  cu130 wheels are fine even though the system CUDA toolkit is newer (13.5).
- In a sandboxed shell `nvidia-smi` and `torch.cuda.is_available()` fail — environmental,
  not a project bug.

## Decided (don't re-litigate without asking)

- **Case:** Indonesian slang → formal Indonesian (`data/`, see `data/README.md`). Why not a
  model from the brief's §3.2 list is argued in `docs/TUTORIAL.md`.
- **Model:** `unsloth/Qwen3-1.7B-unsloth-bnb-4bit`, QLoRA 4-bit, LoRA r=16 / alpha=32,
  chat template `qwen3-instruct`.
- **Deployment:** GGUF `q4_k_m` served with `llama-server` (also verified on Ollama via
  `deploy/Modelfile`), sized for a 6 GB VRAM GPU.
- **Publication format:** Markdown tutorial at `docs/TUTORIAL.md`.

Nothing is open right now — confirm with the user before changing any of the above.

## Non-negotiable deliverables

1. Comprehensive step-by-step tutorial, replicable by a third party, with supporting
   illustrations (flow diagram, screenshots, infographic).
2. Code artifacts: notebook (`.ipynb`) or Python scripts.
3. A public Git repository link.
4. A working local deployment plus a demo proving a **measurable before/after difference**
   between the base model and the fine-tuned model on the chosen custom case.

## Language convention

Write all project docs in **English** — `README.md`, `data/README.md`, and the notebook
markdown cells. Keep code, identifiers, file paths, and technical terms in their original
form. The brief itself is in Indonesian, but it does not require the tutorial to be.

## Team roles

| Member | Role (from the brief) | Owns |
|---|---|---|
| Moreno Cello Rhythm | Project Lead & Setup | repo scaffold, uv env, QLoRA notebook pipeline, Linux/Windows setup guides |
| Adhyatma Chrysostomos Davu | Data Engineer & ML / Fine-Tuning Engineer | case choice, dataset build + analysis, training, hyperparameters, loss curve |
| Maliki Kadafa Tsaqif | Deployment & Integration Specialist | GGUF `q4_k_m` export, `llama-server` / Ollama / LM Studio serving, demo UI |
| Mohamed Ali Ibrahim | Technical Writer & QA Engineer | before/after evaluation, functional testing, tutorial and report |

Workflow: Moreno sets up the pipeline → Davu builds the dataset and trains → Dafa deploys →
Ali tests and documents, writing each step up as it lands. Detail in `README.md`
§ "Team & job desks".

## Grading rubric → completion criteria

Total 100 points. The tutorial document must explicitly cover each of these, since a grader
reads the document, not the code:

| Criterion | Weight | Must show |
|---|---|---|
| Tutorial document quality & structure | 25% | architecture, reproducible steps from install to testing, screenshots, error handling |
| Dataset preparation & preprocessing | 20% | clean custom dataset, correct format (JSONL/tokenized), minimum data volume, brief data analysis |
| Fine-tuning & AI technical work | 25% | successful training with a logically decreasing loss curve, justified LoRA rank/alpha, attached logs |
| Deployment & demo | 20% | model runs locally, responsive, visibly different custom output before vs. after |
| Contribution & teamwork | 10% | all four roles clearly visible in the document; each member can answer during Q&A |

## Repo hygiene

`.gitignore` excludes `.venv/`, `outputs/`, `*.gguf`, `*.safetensors`, `checkpoints/`,
`unsloth_compiled_cache/`, `.deepzora/` and `data/raw/stif/` (re-downloaded by
`scripts/prepare_dataset.py`). Committed on purpose: `data/train.jsonl`, `data/test.jsonl`,
`data/raw/manual_pairs.tsv`, `data/analysis/`, `results/`, `scripts/`, `docs/` and `logs/`.
Weights and the GGUF stay out of git.

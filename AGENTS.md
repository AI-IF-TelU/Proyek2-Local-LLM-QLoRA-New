# Project Instructions

## What this is

Group project for **CAK4KBB3 2026-1 — Proyek 2: Fine-Tuning Local LLM**.
Goal: fine-tune a local Generative AI model for a custom domain, deploy it locally,
and document the whole process as a replicable step-by-step tutorial.

The single source of truth for requirements is the assignment brief:

- `[CAK4KBB3 2026-1] Panduan Proyek 2 - Local LLM.md` (quote the path — it has spaces and brackets)

Read that file before changing scope. It is written in Indonesian and is the graded contract.

## Current state

`uv` project (Python 3.13) with an Unsloth QLoRA notebook — the training run is already
recorded in `results/`.

- Dependencies installed in `.venv`: `unsloth 2026.12.9`, `torch 2.14.1+cu130`
  (`torch.version.cuda == 13.0`, the highest Unsloth accepts), `transformers 5.18.0`,
  `trl 1.19.0`, `datasets 4.8.5`, `bitsandbytes 0.51.0`, `matplotlib 3.11.2`.
- `notebooks/finetune_qwen3_1.7b.ipynb` — baseline → LoRA → training → before/after → GGUF.
- `docs/SETUP_LINUX.md` / `docs/SETUP_WINDOWS.md` — per-platform onboarding + how to continue.
- `data/train.jsonl` (2,099) / `data/test.jsonl` (364) — slang → formal Indonesian, built by
  `scripts/prepare_dataset.py` from STIF-Indonesia (MIT) + `data/raw/manual_pairs.tsv`.
- Base model `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` is already in the Hugging Face cache.
- `docs/TUTORIAL.md` is the tutorial deliverable; `docs/DEPLOYMENT.md` covers GGUF serving.
- `results/` holds the recorded evidence: `loss_curve.png`, `trainer_state.json`,
  `before.json` / `after.json`, `gguf_eval.json`, `ollama_eval.json`, and screenshots.
- Remote: `git@github.com:AI-IF-TelU/Proyek2-Local-LLM-QLoRA-New.git` (public). The history is
  iterative — one commit per workflow step — so read `git log` before reshaping it.

### Verified commands

```bash
uv sync                # create .venv (Python 3.13) + install dependencies
uv run jupyter lab     # run notebooks/finetune_qwen3_1.7b.ipynb
llama-server --port 8080 -m outputs/gguf/.../model-Q4_K_M.gguf --jinja   # after export
```

### API facts verified against the installed versions (do not "fix" these)

- TRL 1.19: `SFTConfig(max_length=...)` — `max_seq_length` does **not** exist;
  `SFTTrainer(processing_class=tokenizer)` — `tokenizer=` does **not** exist.
- Unsloth defaults `packing` to **True**; the notebook sets `packing=False` for small VRAM.
- `import unsloth` **before** `trl`/`transformers` so Unsloth's patches apply first.
- `get_chat_template(tokenizer, chat_template="qwen3-instruct")` exists and contains
  **no** `<think>` block; EOS is `<|im_end|>`. Do not add `<think>` to dataset rows.
- Unsloth rejects `torch.version.cuda` outside `11.8 / 12.1 / 12.4 / 12.6 / 12.8 / 13.0`;
  cu130 wheels are fine even though the system CUDA toolkit is newer (13.5).
- In a sandboxed shell `nvidia-smi` and `torch.cuda.is_available()` fail — environmental,
  not a project bug.

## Open decisions

- **Publication format:** PDF/Markdown README · PPTX · video tutorial · online blog.

Decided (don't re-litigate without asking): case **Indonesian slang → formal Indonesian**
(dataset in `data/`, see `data/README.md`), base model `unsloth/Qwen3-1.7B-unsloth-bnb-4bit`,
QLoRA 4-bit with LoRA r=16 / alpha=32, chat template `qwen3-instruct`, serving via
`llama-server` / `llama-cli` with GGUF `q4_k_m`, sized for a 6 GB VRAM GPU.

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

## Team roles (4 members, from the brief)

| Role | Owns |
|---|---|
| Data Engineer & Prep Specialist | data collection, curation, cleaning, formatting to JSONL / HF dataset |
| ML / Fine-Tuning Engineer | training runs, hyperparameters, LoRA/QLoRA setup, loss curves |
| Deployment & Integration Specialist | GGUF conversion, Ollama/LM Studio integration, Streamlit/Gradio UI |
| Technical Writer & QA Engineer | functional testing / output evaluation, main tutorial document |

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

`.gitignore` already excludes `.venv/`, `outputs/`, `*.gguf`, `*.safetensors`, `checkpoints/`,
and `unsloth_compiled_cache/`. Commit the notebook, dataset-prep code, the sample dataset
schema, and the training logs the rubric asks to be attached — not checkpoints or weights.

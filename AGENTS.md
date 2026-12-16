# Project Instructions

## What this is

Group project for **CAK4KBB3 2026-1 — Proyek 2: Fine-Tuning Local LLM**.
Goal: fine-tune a local Generative AI model for a custom domain, deploy it locally,
and document the whole process as a replicable step-by-step tutorial.

The single source of truth for requirements is the assignment brief:

- `[CAK4KBB3 2026-1] Panduan Proyek 2 - Local LLM.md` (quote the path — it has spaces and brackets)

Read that file before changing scope. It is written in Indonesian and is the graded contract.

## Current state

The repository is a stub. It contains only the brief above.

- No source code, notebooks, datasets, manifests, or dependency files exist yet.
- No build, training, or test commands exist yet — **do not document or run commands
  that have not been verified to exist in this repo**.
- No `.git` directory yet; the brief requires a Git repository link, so git must be
  initialized before the deliverable is submitted.

## Open decisions

These have not been chosen. Do not silently pick one; confirm with the user first.

- **Case:** custom chatbot/agent · text-to-text domain task · text-to-image (diffusion LoRA).
- **Model:** Llama 3/3.2 (1B/3B/8B), Mistral 7B, Phi-3 (3.8B), Gemma 2 (2B/9B), Qwen 2.5 (1.5B/7B),
  or Stable Diffusion v1.5 / SDXL for the vision path.
- **Fine-tuning stack:** Unsloth · Hugging Face AutoTrain · LLaMA-Factory
  (LoRA/QLoRA; brief targets 8–16 GB VRAM).
- **Local serving:** Ollama · LM Studio · CLI · simple API (Streamlit/Gradio UI expected).
- **Publication format:** PDF/Markdown README · PPTX · video tutorial · online blog.

## Non-negotiable deliverables

1. Comprehensive step-by-step tutorial, replicable by a third party, with supporting
   illustrations (flow diagram, screenshots, infographic).
2. Code artifacts: notebook (`.ipynb`) or Python scripts.
3. A public Git repository link.
4. A working local deployment plus a demo proving a **measurable before/after difference**
   between the base model and the fine-tuned model on the chosen custom case.

## Language convention

Tutorial, report, and demo UI text are deliverables for an Indonesian course → write them in
**Indonesian**. Keep code, identifiers, file paths, and technical terms in their original form.
This file and internal working notes are in English.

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

Once training starts, keep datasets, checkpoints, and GGUF/quantized weights out of version
control (add a `.gitignore` when the first code lands); commit the scripts, notebooks, the
dataset-prep code, and the training logs the rubric asks to be attached.

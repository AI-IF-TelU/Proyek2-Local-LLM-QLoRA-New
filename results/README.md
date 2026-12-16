# Training results — run of 2026-12-16

Copied from `outputs/` (gitignored) after running `notebooks/finetune_qwen3_1.7b.ipynb`
end to end. Model weights are not included.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Windows 11 |
| Stack | Python 3.13, torch 2.14.1+cu126, unsloth 2026.12.9, trl 1.19.0 |
| Data | `data/train.jsonl` — 2,099 rows (median 70 tokens, max 180) |
| LoRA | r=16, alpha=32, all attention + MLP projections — 17.4M trainable params (1.00%) |
| Training | 3 epochs, batch 1 × grad-accum 8, lr 2e-4, adamw_8bit, loss on assistant tokens only |
| Steps / runtime | 789 steps, 25.1 min |
| Peak VRAM | 1.87 GB |

## Loss

![loss curve](loss_curve.png)

| Window | Mean loss |
|---|---:|
| first 10 steps | 2.290 |
| end of epoch 1 (steps 254–263) | 0.644 |
| end of epoch 2 (steps 517–526) | 0.425 |
| last 10 steps | 0.162 |
| whole run (`train_loss`) | 0.414 |

Full per-step log: `trainer_state.json` (`log_history`).

The loss drops in a step at each epoch boundary (≈263 and ≈526), a sign the model starts
to memorise the training rows. No validation loss was computed in this run; the full
`data/test.jsonl` evaluation is still to do.

## Before vs after (held-out sentences from `data/test.jsonl`)

Prompt: `Ubah kalimat berikut ke Bahasa Indonesia baku:` + newline + the sentence.

| Input | Before (base model) | After (fine-tuned) |
|---|---|---|
| halo kenapa simpati akhir2 ini didaerah saya lemot sekalii | `<think> Okay, the user wants to translate a sentence from Indonesian to Standard Indonesia…` | Halo. Kenapa simpati akhir-akhir ini di daerah saya lambat sekali? |
| ngga berani, takut drivernya kena masalah | `<think> Okay, the user wants me to translate the Indonesian sentence "ngga berani, takut d…` | Tidak berani, takut pengemudinya terkena masalah. |
| kok malah tambah lemot jaringan saya | `<think> Okay, the user wants to convert the Indonesian sentence "kok malah tambah lemot ja…` | Mengapa malah jaringan saya tambah lambat? |
| yg penting udh usaha, hasilnya serahin aja | `<think> Okay, the user wants to translate the Indonesian sentence "yg penting udh usaha, h…` | Yang penting sudah usaha. Hasilnya serahkan saja. |
| krn hujan deres, kelasnya jadi online | `<think> Okay, the user wants me to translate the sentence "krn hujan deres, kelasnya jadi …` | Karena hujan deras, kelasnya jadi online. |
| gw setuju bgt sama pendapat lo | `<think> Okay, the user wants to translate the sentence "gw setuju bgt sama pendapat lo" in…` | Saya sangat setuju dengan pendapatmu. |

Full outputs: `before.json`, `after.json`. Generation uses sampling (temperature 0.7),
so a rerun gives slightly different text.

Before fine-tuning the base model always opens a long English `<think>` block and runs out
of the 256-token budget without giving a rewrite. After fine-tuning it answers with one
formal sentence. Remaining errors follow the STIF labels (`online` kept, `kenapa` not
changed to `mengapa`).

## GGUF export

Failed on native Windows in this run: Unsloth's prebuilt llama.cpp zip did not extract
(path too long), and the fallback build could not install OpenSSL via winget. The LoRA
adapter and the merged 16-bit model were saved (in `outputs/`, not committed); GGUF
conversion is handed to deployment.

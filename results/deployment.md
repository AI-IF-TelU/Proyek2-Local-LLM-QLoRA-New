# Deployment results — run of 2026-12-17

GGUF conversion, quantization, local serving verification, and throughput benchmarks for
the first training run (`results/README.md`, 2026-12-16). Model weights are **not**
committed (`outputs/` and `*.gguf` are gitignored).

Owner: Dafa (Deployment & Integration Specialist).

## Environment

| Item | Value |
|---|---|
| Machine | Apple M4 (`arm64`), 24 GiB unified memory, macOS 27.3 (Build 26C62) |
| `llama.cpp` | build `7830` (`080b16199`, Homebrew), `Metal,BLAS` backend, 4 threads |
| Ollama | `0.15.5` (local daemon) |
| Converter Python | Python `3.14.2` in `.venv` (`--system-site-packages`) with `gguf 0.19.0`, `torch 2.10.0`, `transformers 5.24.0`, `safetensors 0.8.0`, `numpy 2.4.1` |

## 1. GGUF conversion & quantization

Because Unsloth's `save_pretrained_gguf` failed on native Windows, the exported
`outputs/merged_16bit/` directory was converted directly on macOS via
`python3 scripts/convert_to_gguf.py` (see [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md)).

| Item | Value |
|---|---|
| Input | `outputs/merged_16bit/` — `Qwen3ForCausalLM`, `bfloat16`, `3.22 GiB` |
| Chat template check | `chat_template.jinja` verified clean (ChatML `qwen3-instruct`, no `<think>` block, `eos_token_id: 151645`) |
| Intermediate | `qwen3-1.7b-slang-baku-f16.gguf` — `3.21 GiB` (`3281.97 MiB` tensor size; deleted after quantization) |
| Output | `outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf` — **`1.03 GiB`** (`1,101,457,408` bytes; `1050.43 MiB` quantized tensor size; ~3.1× smaller) |
| Parameters | `1.72 B` (`1,720,574,976` params, 28 layers, `n_embd=2048`, `n_vocab=151936`, `n_ctx_train=40960`) |
| SHA-256 | `6e6a391670013ca641457540413b77baa91c79a092c8f67c4a446b8a57c7a0b3` |
| Runtime | convert `15.4s` \| quantize `12.3s` (`llama-quantize` `12123.07 ms`) |

## 2. Throughput benchmark (`llama-bench`)

Command:

```bash
llama-bench -m outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf -p 512 -n 128
```

| model | size | params | backend | threads | test | t/s |
|---|---:|---:|---|---:|---|---:|
| qwen3 1.7B Q4_K - Medium | 1.03 GiB | 1.72 B | Metal,BLAS | 4 | `pp512` | `869.80 ± 17.34` |
| qwen3 1.7B Q4_K - Medium | 1.03 GiB | 1.72 B | Metal,BLAS | 4 | `tg128` | `69.97 ± 0.89` |

## 3. Runtime verification (6 held-out prompts)

Both `llama-server` (port `8081`, because port `8080` was occupied by Docker on this
machine) and Ollama (`ollama create qwen3-slang-baku -f deploy/Modelfile`, `1.1 GB`, ID
`ca902869446d`) were evaluated against the same 6 held-out prompts from
[`before.json`](before.json) using `scripts/eval_deployment.py` (`temperature=0.7`,
`top_p=0.8`, `max_tokens=256`).

| Runtime | Result file | `<think>` leaks | Empty | Mean latency | Median latency | Mean tok/s | Median tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `llama-server` (`Q4_K_M`) | [`gguf_eval.json`](gguf_eval.json) | 0 / 6 | 0 / 6 | `0.2942s` | `0.2601s` | `73.97`* | `74.11`* |
| Ollama (`qwen3-slang-baku`) | [`ollama_eval.json`](ollama_eval.json) | 0 / 6 | 0 / 6 | `0.5203s`† | `0.3385s` | `38.79`* | `44.73`* |

\* `llama-server` reports decode-only speed (`timings.predicted_per_second`). Ollama's
`/v1/chat/completions` endpoint omits that field, so `eval_deployment.py` falls back to
wall-clock end-to-end throughput (`completion_tokens / latency_s`), which includes prompt
processing and HTTP overhead.  
† Includes `1.46s` cold model load on the first prompt; warm prompts 2–6 took `0.30–0.36s`.

### Side-by-side outputs

Prompt prefix: `Ubah kalimat berikut ke Bahasa Indonesia baku:\n`

| Input | Before (base) | Notebook (4-bit LoRA) | `llama-server` (`Q4_K_M`) | Ollama (`Q4_K_M`) |
|---|---|---|---|---|
| halo kenapa simpati akhir2 ini didaerah saya lemot sekalii | `<think>…` (hits 256-token cap) | Halo. Kenapa simpati akhir-akhir ini di daerah saya lambat sekali? | Halo, kenapa simpati akhir-akhir ini di daerah saya lambat sekali? | Halo. Kenapa simpati akhir-akhir ini di daerah saya lambat sekali? |
| ngga berani, takut drivernya kena masalah | `<think>…` (hits 256-token cap) | Tidak berani, takut pengemudinya terkena masalah. | Tidak berani, takut pengemudinya terkena masalah. | Tidak berani, takut drivernya kena masalah. |
| kok malah tambah lemot jaringan saya | `<think>…` (hits 256-token cap) | Mengapa malah jaringan saya tambah lambat? | Mengapa malah jaringan saya tambah lambat? | Mengapa malah jaringan saya tambah lambat? |
| yg penting udh usaha, hasilnya serahin aja | `<think>…` (hits 256-token cap) | Yang penting sudah usaha. Hasilnya serahkan saja. | Yang penting sudah usaha, hasilnya serahkan saja. | Yang penting sudah usaha, hasilnya serahkan saja. |
| krn hujan deres, kelasnya jadi online | `<think>…` (hits 256-token cap) | Karena hujan deras, kelasnya jadi online. | Karena hujan deras, kelasnya jadi online. | Karena hujan deras, kelasnya jadi online. |
| gw setuju bgt sama pendapat lo | `<think>…` (hits 256-token cap) | Saya sangat setuju dengan pendapatmu. | Saya sangat setuju dengan pendapat kamu. | Saya sangat setuju dengan pendapat kamu. |

Minor wording differences across runs (`Halo,` vs `Halo.`, `pendapat kamu` vs
`pendapatmu`, `drivernya` vs `pengemudinya`) come from stochastic sampling
(`temperature=0.7`). No `<think>` block appeared in either runtime.

### Live demo screenshots (`llama-server`)

![llama-server Web UI demo](demo_ollama_server.png)

*`qwen3-1.7b-slang-baku-Q4_K_M.gguf` served via `llama-server` on `http://127.0.0.1:8081` (`11` tokens, `0.15s`, `73.20 tokens/s`, no `<think>` block).*

![llama-server terminal startup and timing log](demo_llama_server_log.jpg)

*`python3 scripts/serve_local.py --port 8081` log confirming Apple M4 Metal (Flash Attention enabled), ChatML template with `thinking = 0`, and timing for the same request (`prompt eval`: `162.37 ms` / `30` tokens at `184.77 tok/s`; `eval`: `150.28 ms` / `11` tokens at `73.20 tok/s`; `total`: `312.65 ms`).*

## 4. Full held-out test set (`data/test.jsonl`, 364 rows)

Command (against `llama-server` on port `8081`, greedy decoding):

```bash
python3 scripts/eval_deployment.py \
  --base-url http://127.0.0.1:8081/v1 \
  --full-test --temperature 0
```

Full predictions are saved in [`gguf_test_predictions.json`](gguf_test_predictions.json)
for downstream QA evaluation.

| Metric | Value |
|---|---:|
| Rows evaluated | `364` (`354` STIF + `10` manual) |
| `finish_reason == "stop"` | `364 / 364` (0 truncations; max `62` completion tokens) |
| `<think>` leaks | `0 / 364` |
| Empty outputs | `0 / 364` |
| Latency (mean / median / max) | `0.6536s` / `0.5615s` / `2.7021s` |
| Decode speed (mean / median) | `55.57` / `57.91 tok/s` |
| Strict exact match (all) | `23 / 364` (`6.32%`) |
| Strict exact match (case-insensitive) | `23 / 364` (`6.32%`) — STIF `21/354` (`5.9%`), manual `2/10` (`20.0%`) |

Strict exact match only counts character-identical rewrites and penalizes valid
paraphrases or punctuation differences (for example, `Saya mendapat nilai A di mata kuliah
itu.` vs `Saya mendapatkan a di mata kuliah itu.`, or `Memang benar apa yang kamu katakan.`
vs `Memang benar apa kata kamu?`).

## 5. Notes & open items

- **Port `8080` conflict:** On this Mac, Docker Desktop occupied `127.0.0.1:8080`, so
  `llama-server` was run with `--port 8081`. `scripts/eval_deployment.py` was updated to
  raise a clear error if a non-JSON response is returned by another service on the same port.
- **Ollama CLI warning:** Ollama `0.15.5` prints `MLX: Failed to load symbol:
  mlx_metal_device_info` on macOS 27.3; GGUF import and inference succeeded normally.
- **LM Studio:** Not installed on this machine; GUI import steps are documented in
  [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) and left unexecuted here.
- **Screenshots:** Both `llama-server` screenshots are attached above
  ([`demo_ollama_server.png`](demo_ollama_server.png) for the Web UI and
  [`demo_llama_server_log.jpg`](demo_llama_server_log.jpg) for the terminal startup/timing
  log); an optional `ollama run` terminal screenshot can still be added if Ali wants one
  for the final tutorial.

# Log Interaksi AI — Dafa (2026-12-17)

- **Anggota:** Maliki Kadafa Tsaqif (`103012340185`)
- **Peran:** Deployment & Integration Specialist
- **Tool / model:** Antigravity (Google DeepMind), model Gemini 4 — macOS 27.3 (Apple M4, 24 GiB RAM), Python 3.14.2
- **Tujuan sesi:** memeriksa kondisi repo setelah update dari Davu (ekspor GGUF gagal di Windows), menyiapkan skrip konversi/serving/evaluasi + `Modelfile` Ollama + panduan deployment, lalu mengeksekusi konversi GGUF `Q4_K_M`, pengujian `llama-server` & Ollama, dan benchmark `llama-bench`.
- **Hasil di repo:** commit `7eec8be` (Fase 1: skrip, `Modelfile`, `docs/DEPLOYMENT.md`), ditambah artefak Fase 2 (`results/deployment.md`, `results/gguf_eval.json`, `results/gguf_test_predictions.json`, `results/ollama_eval.json`, update `scripts/eval_deployment.py`, update `README.md`, dan log ini).

---

## 1. Review tugas dan sinkronisasi setelah pull

**Prompt:**

> check this project2's assignment
>
> there are changes made by my friend davu and i just pulled it, check again and redo the plan

**Respons AI:**

- Memeriksa `[CAK4KBB3 2026-1] Panduan Proyek 2 - Local LLM.md`, `AGENTS.md`, `README.md`, `results/README.md`, dan 10 commit baru dari Davu (`8b676af` → `3cbd01c`).
- Mengonfirmasi kasus sudah dipilih (**slang Indonesia → Bahasa Indonesia baku**, 2.099 train / 364 test) dan training pertama selesai (loss 2,290 → 0,162).
- Menemukan bahwa ekspor GGUF gagal di Windows native (zip `llama.cpp` *path too long* dan instalasi OpenSSL gagal via `winget`), sehingga `outputs/merged_16bit/` diserahkan ke bagian deployment.
- Mengecek perangkat lokal (Apple M4, 24 GiB RAM): Homebrew `llama.cpp` (`convert_hf_to_gguf.py`, `llama-quantize`, `llama-server`, `llama-cli`, `llama-bench`) dan `ollama` sudah terpasang, sehingga konversi dan serving bisa dijalankan langsung di macOS tanpa CUDA.
- Menyesuaikan rencana agar tetap menghormati kesepakatan grup (pakai Web UI bawaan `llama-server` tanpa menambah web app terpisah) dan mengikuti konvensi repo (skrip hanya memakai *standard library* Python agar `pyproject.toml`/`uv.lock` tim CUDA tidak terganggu, dokumentasi dalam bahasa Inggris, dan tanpa baris co-author AI di pesan commit).

## 2. Pembuatan skrip deployment, `Modelfile`, dan dokumentasi (Fase 1)

**Prompt:**

> yeah go on

**Langkah AI:**

1. Membuat `scripts/convert_to_gguf.py` — wrapper *standard library* untuk `convert_hf_to_gguf.py` (`f16`) + `llama-quantize` (`Q4_K_M`), dengan deteksi otomatis `.venv`, flag `--check`, `--dry-run`, `--force`, dan penghapusan otomatis file perantara `f16`.
2. Membuat `deploy/Modelfile` — konfigurasi Ollama dengan path relatif `../outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf`, template ChatML tanpa blok `<think>`, stop token `<|im_end|>` dan `<|im_start|>`, serta parameter sampling yang sama dengan notebook (`temperature 0.7`, `top_p 0.8`, `top_k 20`, `num_ctx 1024`).
3. Membuat `scripts/serve_local.py` — otomatis mencari `*.gguf` di `outputs/gguf/` (memprioritaskan `Q4_K_M`) dan menjalankan `llama-server --jinja --ctx-size 1024`.
4. Membuat `scripts/eval_deployment.py` — klien OpenAI-compatible (`/v1/chat/completions`) untuk mengevaluasi 6 prompt sampel dari `results/before.json` maupun seluruh 364 baris `data/test.jsonl` (`--full-test`), sekaligus mendeteksi kebocoran `<think>` (di `content` maupun `reasoning_content`) dan mencatat latency serta `tok/s`.
5. Membuat `docs/DEPLOYMENT.md` — panduan konversi GGUF, serving di macOS/Linux/WSL2, impor Ollama & LM Studio, evaluasi/benchmark, dan tabel *troubleshooting*.
6. Menambahkan quoting `shlex.join` pada log perintah agar path yang mengandung spasi (`Gen AI`) aman saat disalin, lalu memverifikasi seluruh skrip dengan `py_compile`, `--check`, `--dry-run`, dan *mock* HTTP server lokal.

**Masalah & solusi:**

| Masalah | Solusi |
|---|---|
| `convert_hf_to_gguf.py` gagal dengan `ModuleNotFoundError: No module named 'gguf'` (Python 3.14.2 sudah punya `torch`, `transformers`, `safetensors`, `numpy`, `sentencepiece`) | Membuat `.venv` lokal yang sudah di-gitignore (`python3 -m venv --system-site-packages .venv`) dan memasang `gguf 0.19.0` tanpa mengubah Python global maupun `uv.lock`. Dicek ulang dengan `python3 scripts/convert_to_gguf.py --check` (OK) dan `--print-supported-models` (mendukung `Qwen3ForCausalLM`). |

## 3. Konversi GGUF, evaluasi, dan benchmark (Fase 2)

**Prompt:**

> added the merged_16bits/ now what

**Langkah AI:**

1. Memeriksa `outputs/merged_16bit/` (`Qwen3ForCausalLM`, `bfloat16`, `3,22 GiB`) dan memverifikasi `chat_template.jinja` tidak memuat blok `<think>` (`eos_token_id: 151645`).
2. Menjalankan `python3 scripts/convert_to_gguf.py`:
   - `merged_16bit` (`3,22 GiB`) → `f16` (`3,21 GiB`) → `qwen3-1.7b-slang-baku-Q4_K_M.gguf` (**`1,03 GiB`**, `1.101.457.408` byte, ~3,1× lebih kecil).
   - Waktu: konversi `15,4s`, kuantisasi `12,3s`. File `f16` perantara otomatis dihapus.
3. Menjalankan `llama-bench -m outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf -p 512 -n 128` (`Metal,BLAS`, 4 thread):
   - `pp512`: `869,80 ± 17,34 t/s`
   - `tg128`: `69,97 ± 0,89 t/s`
4. Menjalankan `llama-server` di port `8081` dan mengevaluasi:
   - 6 prompt sampel (`results/gguf_eval.json`, `temperature=0.7`): `0/6` `<think>` leak, `0/6` kosong, median latency `0,2601s`, median `74,11 tok/s`.
   - 364 baris `data/test.jsonl` (`results/gguf_test_predictions.json`, `temperature=0.0`): `364/364` berhenti dengan `finish_reason: stop` (maks. 62 token), `0/364` `<think>` leak, `0/364` kosong, median latency `0,5615s`, median `57,91 tok/s`, *strict exact match* `23/364` (`6,32%`).
5. Menguji integrasi Ollama (`ollama create qwen3-slang-baku -f deploy/Modelfile`, `1,1 GB`) dan menjalankan evaluasi 6 prompt (`results/ollama_eval.json`): `0/6` `<think>` leak, `0/6` kosong, median latency `0,3385s` (`1,46s` pada prompt pertama karena *cold load*).
6. Menulis `results/deployment.md`, memperbarui `README.md`, dan mencatat sesi ini di `logs/dafa/2026-12-17_deployment-gguf.md`.

**Masalah & solusi:**

| Masalah | Solusi |
|---|---|
| `llama-server` gagal bind di port `8080` (`couldn't bind HTTP server socket`) dan `eval_deployment.py` terkena `JSONDecodeError` karena Docker Desktop memakai port `8080` dan mengembalikan body kosong | Menjalankan `llama-server` di port `8081` (`--port 8081`), serta memperbarui `scripts/eval_deployment.py` agar menangani respons non-JSON dengan pesan error yang jelas (mengembalikan exit code `1`). |
| Ollama `0.15.5` mencetak `MLX: Failed to load symbol: mlx_metal_device_info` di macOS 27.3 | Tidak menghambat eksekusi; `ollama create` dan inferensi `/v1/chat/completions` berjalan normal dan dicatat di `results/deployment.md`. |

## Tindak lanjut

- Tangkapan layar Web UI `llama-server` (`results/demo_ollama_server.png`) dan log terminal startup/timing (`results/demo_llama_server_log.jpg`) sudah ditambahkan dan ditautkan di `results/deployment.md` (opsional: tambah tangkapan layar terminal `ollama run` jika diperlukan Ali).
- Unggah `outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf` ke Google Drive atau Hugging Face Hub (bukan Git) agar anggota lain bisa menjalankan demo.
- Pastikan konfirmasi tim terkait status `Demo UI (Streamlit/Gradio)` di `README.md` (Web UI bawaan `llama-server` sudah berfungsi).

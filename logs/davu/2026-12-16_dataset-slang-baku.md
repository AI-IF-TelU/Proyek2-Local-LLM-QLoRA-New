# Log Interaksi AI — Davu (2026-12-16)

- **Anggota:** Adhyatma Chrysostomos Davu (`103012340479`)
- **Peran:** Data Engineer & ML / Fine-Tuning Engineer
- **Tool / model:** Claude Code (ekstensi VS Code), model Claude Opus 5.5 — Windows 11, Python 3.12
- **Tujuan sesi:** menetapkan pembagian jobdesk tim, menyiapkan folder log, lalu memilih kasus
  custom domain dan membangun dataset fine-tuning beserta analisisnya.
- **Hasil di repo:** commit `8b676af`, `769fa34`, `de6dd71`, `a7dd302`, `a136347`, `054f74c`

---

## 1. Pembagian jobdesk dan folder log

**Prompt:**

> jadi anggota nya ada moreno, davu, dafa, dan ali. dan yang push pertama itu moreno. yang
> kedua itu davu which is aku. dafa bagian deployment dan ali dokumentasi. nah aku ngapain?
> sekalain tulis jobdesknya ya di readme biar tau. kalo belum ada folder log buat naruh log
> chat AI masing2 orang tolong buatin

> dfa bagiam deployment dan ali laporan dan dokumentasi

**Respons AI:**

- Membaca panduan proyek (`[CAK4KBB3 2026-1] Panduan Proyek 2 - Local LLM.md`) dan `AGENTS.md`.
  Panduan memberi empat peran: Data Engineer, ML/Fine-Tuning Engineer, Deployment & Integration,
  Technical Writer & QA.
- Dafa → Deployment & Integration, Ali → Technical Writer & QA (laporan dan dokumentasi).
  Moreno sudah membuat scaffold dan notebook QLoRA, jadi diberi peran ML/Fine-Tuning Engineer.
  Sisanya, **Davu → Data Engineer & Prep Specialist**, yang juga merupakan langkah berikutnya
  di Status README (dataset masih placeholder).
- Menambahkan tabel *Team & job desks* dan alur kerja ke `README.md`.
- Koreksi di akhir sesi: training juga saya kerjakan (*"kan aku yang ngerjain"*), jadi peran
  saya menjadi Data Engineer & ML / Fine-Tuning Engineer, dan Moreno menjadi Project Lead & Setup.
- Membuat `logs/moreno/`, `logs/davu/`, `logs/dafa/`, `logs/ali/` dan `logs/README.md`
  (format penamaan dan isi wajib tiap log).

**Masalah & solusi:**

- Commit awal memuat baris co-author nama AI. Atas permintaan saya
  (*"pushnya jangan sampai ada nama claude btw"*), pesan dua commit itu ditulis ulang dan
  di-push dengan `--force-with-lease`. Isi file tidak berubah.

## 2. Memilih kasus dan sumber data

**Prompt:**

> nah, kerjakan jobdeskku. swecara keseluruhan ada di situ tubesnya disuruh apa

**Respons AI:** `AGENTS.md` menyatakan pemilihan kasus adalah keputusan tim, jadi AI bertanya
dulu dengan pilihan kasus dari panduan:

| Pilihan | Catatan dari AI |
|---|---|
| **Slang → baku** (dipilih) | Before/after paling terlihat, kalimat pendek (muat di 6 GB VRAM), risiko halusinasi rendah untuk model 1.7B |
| CS regulasi kampus | Butuh dokumen peraturan resmi; model kecil rawan mengarang pasal |
| Asisten hukum KUHP | Risiko jawaban hukum yang salah tinggi |
| Iklan bahasa daerah | Kualitas sulit dinilai kalau tim tidak fasih |

Untuk sumber data, saya memilih **campuran**: dataset publik sebagai inti, ditambah contoh
buatan sendiri untuk variasi.

**Alasan:** kasus slang → baku punya target yang jelas (satu kalimat baku), sehingga
perbedaan sebelum dan sesudah fine-tuning bisa dinilai langsung.

## 3. Membangun dataset

**Langkah AI:**

1. Mencari dataset publik dan menemukan **STIF-Indonesia** (lisensi MIT, 2.499 pasangan
   informal → formal dari tweet customer service). Commit-nya dikunci
   (`4bb2d90f`) agar hasil bisa direproduksi.
2. Menulis `data/raw/manual_pairs.tsv`: 106 pasangan slang sehari-hari / Gen-Z / kampus /
   belanja online (`mager`, `gabut`, `otw`, `bucin`, `gue`/`lo`) yang tidak ada di STIF.
3. Menulis `scripts/prepare_dataset.py` (hanya standard library): unduh STIF → bersihkan →
   gabungkan → split → `data/train.jsonl` dan `data/test.jsonl` dalam format `messages`.

**Masalah & solusi:**

| Masalah | Solusi |
|---|---|
| STIF sudah di-tokenize (`bisa - bisa .`) | Fungsi `detokenize()` menggabungkan kembali tanda baca dan reduplikasi (`bisa-bisa.`) |
| Data pribadi STIF diganti token `xxxuserxxx` / `xxxnumberxxx` | Diisi nilai fiktif yang sama di kedua sisi; 97 baris dengan jumlah token berbeda dibuang |
| Setelah run pertama masih ada 76 baris dengan placeholder lain | Dicek semua jenisnya (`xxxdatexxx`, `xxxphonexxx`, `xxxtimexxx`, `xxxpercentxxx`, `xxxmoneyxxx`, `xxxemailxxx`), lalu semuanya ditangani; dicek ulang: 0 tersisa |
| STIF semuanya huruf kecil | Huruf pertama tiap kalimat di sisi formal dikapitalisasi |
| 104 baris input = output | Dibatasi 60 agar model belajar tidak mengubah kalimat yang sudah baku, tanpa jadi kebiasaan |
| Risiko kebocoran test ke train | De-duplikasi lintas split; dicek: 0 kalimat sama di train dan test |

**Hasil:** 2.099 baris train (2.003 STIF + 96 manual) dan 364 baris test (354 STIF + 10 manual).
Skrip dijalankan dua kali dan hash file keluarannya identik (deterministik, `SEED = 42`).

## 4. Analisis data

`scripts/analyze_dataset.py` menghasilkan `data/analysis/README.md`, `stats.json`,
`length_hist.png`, dan `top_replacements.png`. Temuan utama:

- Median 12 kata per kalimat (maks. 35), jauh di bawah batas 1024 token notebook.
- 37,4% kata informal berubah saat dijadikan baku.
- Pergantian kata tersering: `min → admin` (238), `yg → yang` (96), `ga → tidak` (81),
  `udah → sudah` (67), `gak → tidak` (64).

## 5. Integrasi ke notebook dan dokumentasi

- Notebook: `DATA_PATH` → `data/train.jsonl`; `EVAL_PROMPTS` diganti 6 kalimat dari
  `data/test.jsonl` (dicek tidak ada di train) dengan instruksi yang sama seperti data latih.
- `data/sample_dataset.jsonl` (placeholder) dihapus.
- `data/README.md` ditulis ulang: sumber, skema, langkah pembersihan, keterbatasan.
- `README.md`, `AGENTS.md`, `docs/SETUP_LINUX.md`, `docs/SETUP_WINDOWS.md` diperbarui.

## Keterbatasan dan tindak lanjut

- Nama merek dari STIF tetap huruf kecil (`bni`, `jne`); sebagian target STIF masih memakai
  kata Inggris (`dear admin`, `follow up`).
- 106 pasangan manual dibuat dengan bantuan AI → **perlu saya cek manual**.
- Ekspor GGUF gagal di Windows (lihat bagian 6) → diteruskan ke Dafa (deployment).

## 6. Setup environment dan training

**Prompt:**

> lanjut training aja, install uv dulu

**Langkah AI dan masalah yang muncul:**

| Masalah | Solusi |
|---|---|
| `uv` belum terpasang | `winget install --id astral-sh.uv -e` |
| `uv sync` di Windows memasang torch CPU (`2.14.1+cpu None False`) | Driver NVIDIA 566.24 hanya mendukung CUDA ≤ 12.7, jadi build `cu126` dipasang ke `.venv` dari index PyTorch tanpa mengubah `uv.lock`; hasil: `2.14.1+cu126 12.6 True`. Dicatat di `docs/SETUP_WINDOWS.md` |
| Run notebook pertama: semua sel `ModuleNotFoundError: No module named 'torch'` | Jupyter memakai Python sistem; dibuat kernel `finetune-venv` di dalam `.venv` lalu notebook dijalankan ulang |
| xformers tidak cocok dengan torch cu126 | Unsloth otomatis memakai attention bawaan PyTorch; training tetap jalan |
| Ekspor GGUF gagal (`Failed to install ShiningLight.OpenSSL.Dev via winget`) | Zip llama.cpp prebuilt gagal diekstrak (path terlalu panjang). Adapter LoRA dan model merged 16-bit sudah tersimpan; konversi GGUF diteruskan ke deployment |

**Hasil training** (RTX 4050 Laptop 6 GB, 789 step, 25 menit, VRAM puncak 1,87 GB):
loss turun dari 2,29 (10 step pertama) ke 0,16 (10 step terakhir). Sebelum fine-tuning,
model dasar selalu membuka blok `<think>` berbahasa Inggris dan kehabisan token tanpa
memberi jawaban; sesudahnya model langsung menjawab satu kalimat baku, misalnya
*"gw setuju bgt sama pendapat lo"* → *"Saya sangat setuju dengan pendapatmu."*
Detail di `results/README.md`.

**Catatan:** loss turun bertingkat di tiap pergantian epoch → kemungkinan mulai menghafal.
Evaluasi pada seluruh `data/test.jsonl` masih perlu dilakukan.

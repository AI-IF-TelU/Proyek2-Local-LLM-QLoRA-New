**PANDUAN PROYEK KELOMPOK:**  **FINE-TUNING LOCAL LLM**

Tugas projek kelompok ini bertujuan untuk memberikan pengalaman praktis kepada mahasiswa dalam melakukan proses fine-tuning dan deploy Local Large Language Model (LLM) atau model Generative AI lainnya untuk menyelesaikan studi kasus spesifik (custom domain). 

Setiap kelompok diwajibkan untuk mendokumentasikan seluruh proses dari awal hingga akhir dalam bentuk tutorial terstruktur dan komprehensif yang dapat direplikasi oleh orang lain.

**1. Instruksi Tugas Umum**

**Format Output Utama:** Dokumen laporan komprehensif berbentuk tutorial langkah-demi-langkah (step-by-step) beserta file code/notebook (.ipynb atau skrip Python) dan link repositori Git.

**Ruang Lingkup Teknis:** Meliputi persiapan dataset, proses fine-tuning (misal menggunakan LoRA/QLoRA), kuantisasi model (jika diperlukan), hingga deployment lokal (menggunakan CLI, Web UI seperti Ollama/LM Studio, atau API sederhana).

**Kriteria Demo:** Model harus dapat diuji langsung dan menunjukkan perbedaan performa atau respons sebelum dan sesudah fine-tuning sesuai dengan kasus kustom yang dipilih.

**Variasi Media Publikasi Tutorial**: Untuk memfasilitasi kreativitas, kelompok Anda dapat memilih salah satu atau kombinasi dari format publikasi tutorial berikut:

Dokumen Tertulis: Berkas PDF, atau dokumen Markdown (README.md) yang komprehensif ditulis dengan bahasa yang santai namun ringkas, sangat jelas, mudah diikuti dari awal sampai akhir. Dokumen wajib dilengkapi dengan ilustrasi pendukung agar bisa mudah diikuti pembaca. (seperti diagram alur sederhana, sketsa, tangkapan layar langkah koding, atau infografis) 

Slide Presentasi: Dek presentasi panduan (tutorial slides / PPTX) yang menyajikan langkah-demi-langkah instruksional, konfigurasi kode, dan panduan replikasi dari awal hingga akhir secara visual.

Video Tutorial: Rekaman demonstrasi teknis, screencast koding, atau video panduan instalasi dan testing yang diunggah ke platform video (misal: YouTube/Drive).

Blog / Artikel Online: Artikel teknis yang dipublikasikan pada platform blog populer seperti Medium, Dev.to, Hashnode, atau blog pribadi/institusi. 

**2. Pembagian Tugas Kelompok (Job Desk)**

Setiap kelompok terdiri dari 4 anggota dengan pembagian peran dan tanggung jawab yang jelas agar kontribusi merata. Contoh pembagian tugas:

**Anggota 1: Data Engineer & Prep Specialist** 

Bertanggung jawab atas pengumpulan, kurasi, pembersihan, dan pemformatan dataset kustom (misal ke format JSONL/Hugging Face dataset) yang akan digunakan untuk fine-tuning.

**Anggota 2: ML/Fine-Tuning Engineer** 

Bertanggung jawab atas proses training/fine-tuning model menggunakan framework seperti Unsloth, Hugging Face AutoTrain, atau LLaMA-Factory. Mengatur hyperparameter dan komputasi (LoRA/QLoRA).

**Anggota 3: Deployment & Integration Specialist** 

Bertanggung jawab mengonversi model hasil fine-tuning (misal ke GGUF jika diperlukan) dan mengintegrasikannya ke framework lokal seperti Ollama atau LM Studio, serta membangun UI sederhana (Streamlit/Gradio).

**Anggota 4: Technical Writer & QA Engineer** 

Bertanggung jawab melakukan pengujian fungsionalitas model (evaluasi output) dan menyusun dokumen laporan utama berbentuk tutorial step-by-step dari awal hingga berhasil.

**3. Ide Kasus & Pilihan Model**

Beberapa contoh variasi kasus yang dapat diangkat:

**3.1 Variasi Ide Kasus**

**Chatbot Kustom / Agen Sederhana:** Customer Support Otomatis untuk regulasi internal kampus, Asisten Hukum berbasis KUHP lokal, atau Chatbot Medis Edukatif (menggunakan dataset tanya-jawab medis).

**Text-to-Text Domain Khusus:** Generator naskah iklan berbahasa daerah (Jawa/Sunda), Penerjemah bahasa gaul/slang ke bahasa Indonesia baku, atau summarizer otomatis dokumen teknis hukum.

**Text-to-Image (Diffusion Models):** Fine-tuning Stable Diffusion menggunakan LoRA untuk menghasilkan aset visual karakter batik Nusantara, arsitektur rumah adat, atau desain karakter game berbasis folklore Indonesia.

**3.2 Pilihan Model yang Direkomendasikan**

**Kategori LLM (Teks):** 

Model-model ini sangat optimal untuk fine-tuning metode QLoRA dengan VRAM terbatas (8GB - 16GB).

Llama 3 / 3.2 (1B/3B/8B) - Sangat powerful untuk teks umum dan penalaran 

Mistral (7B), Phi-3 (3.8B) - Ringan, efisien, dan cocok untuk komputer dengan VRAM terbatas.

Gemma 2 (2B/9B), atau Qwen 2.5 (1.5B/7B) - Model dari Google dengan performa tinggi di kelasnya. 

**Kategori Text-to-Image (Visi):** Stable Diffusion v1.5 atau SDXL (Stable Diffusion Extra Large). Ringan untuk dilatih menggunakan mekanisme LoRA via Kohya_ss atau Hugging Face Diffusers script.

**4. Rubrikasi & Detail Penilaian**

Penilaian projek didasarkan pada kualitas teknis eksekusi, kelengkapan dokumen tutorial, serta pembuktian hasil implementasi model. Total nilai maksimal adalah 100 poin.

| **Kriteria Penilaian** | **Bobot** | **Deskripsi Sangat Baik**  | **Deskripsi Cukup**  |
| undefined | undefined | undefined | undefined |
| Kualitas & Struktur Dokumen Tutorial | 25% | Dokumen sangat terstruktur, memuat arsitektur, langkah replikasi klir dari instalasi hingga testing, dilengkapi screenshot dan error handling. | Dokumen memuat langkah dasar, namun kurang detail di bagian penyelesaian eror atau penjelasan arsitektur. |
| Persiapan & Preprocessing Dataset | 20% | Dataset kustom bersih, diformat dengan benar (JSONL/tokenized), jumlah data memenuhi syarat minimum kasus, ada analisis singkat data. | Dataset siap pakai tetapi variasi data rendah atau preprocessing kurang optimal (banyak duplikasi/noise). |
| Proses Fine-Tuning & Teknis AI | 25% | Proses training berhasil (loss menurun logis), menggunakan parameter yang tepat (LoRA rank/alpha), melampirkan log/kurva training. | Fine-tuning dilakukan, namun hiperparameter kurang optimal atau kurva loss tidak dipantau secara detail. |
| Deployment & Demo Sistem | 20% | Model berhasil di-deploy lokal (Ollama/UI), responsif, dan mampu menunjukkan perbedaan output kustom secara nyata. | Model bisa dijalankan lokal tetapi interface bermasalah atau respons sangat lambat/kurang akurat. |
| Kontribusi & Kerja Kelompok | 10% | Pembagian peran 4 anggota terlihat sangat jelas di dokumen, semua berkontribusi aktif dibuktikan saat sesi presentasi/tanya jawab. | Ada pembagian kerja namun kontribusi tidak merata, hanya didominasi 1-2 anggota saja. |


# Indonesian Slang to Formal Indonesian: QLoRA and Local Deployment

Project: CAK4KBB3 2026-1, Proyek 2. Documentation and QA: Mohamed Ali Ibrahim.
Documentation date: 17 December 2026.

This tutorial explains how the team prepared a custom dataset, fine-tuned
Qwen3-1.7B with QLoRA, exported a GGUF model, and tested it locally. The goal is
to rewrite Indonesian slang into formal Indonesian while preserving meaning.

Repository: [AI-IF-TelU/Proyek2-Local-LLM-QLoRA-New](https://github.com/AI-IF-TelU/Proyek2-Local-LLM-QLoRA-New).
The code is in the [training notebook](../notebooks/finetune_qwen3_1.7b.ipynb)
and [scripts directory](../scripts/).

The dataset, training and original conversion results below come from the team's
committed evidence. Ali's new evidence is the Windows browser testing and terminal
rerun in section 6. Training was not repeated on Ali's laptop for this document.

```mermaid
flowchart LR
    A[STIF pairs and manual slang pairs] --> B[Clean and split data]
    B --> C[Qwen3 1.7B with QLoRA]
    C --> D[Save adapter and merge 16-bit weights]
    D --> E[Convert and quantize to GGUF Q4_K_M]
    E --> F[llama-server: browser chat and local API]
    F --> G[Evaluate meaning, formality and response behavior]
```

## 1. Get the project and choose the workflow

Install Git and clone the repository. In PowerShell:

```powershell
git clone https://github.com/AI-IF-TelU/Proyek2-Local-LLM-QLoRA-New.git
cd Proyek2-Local-LLM-QLoRA-New
```

Run subsequent commands from this repository root. If the folder is already cloned,
open it in VS Code and use **Terminal > New Terminal**.

| Workflow | Requirements | Sections |
|---|---|---|
| Reproduce training | Python 3.13 through uv; NVIDIA CUDA GPU; the team's target is around 6 GB VRAM; approximately 15 GB free disk according to the setup guide | 2–4, then deployment and testing |
| Test an exported model | A Python interpreter for the standard-library testing scripts, llama.cpp, and the team's fine-tuned GGUF | 5–6 |

The recorded training used an RTX 4050 Laptop GPU with 6 GB VRAM. Ali's inference
tests used an RTX 3050 Laptop GPU with approximately 4 GB VRAM, Python 3.12.10,
and llama.cpp's Vulkan backend. Successful inference on this machine does not
establish that the training workflow fits its GPU.

For training, install uv, reopen the terminal, and create the project environment:

```powershell
winget install --id=astral-sh.uv -e
uv --version
uv sync
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The project pins Python 3.13. Confirm CUDA availability before training. The
[Windows setup guide](SETUP_WINDOWS.md) documents the team's CUDA-wheel repair
procedure if torch resolves to a CPU build; the [Linux guide](SETUP_LINUX.md)
covers Linux/WSL. After manually repairing torch, use `uv run --no-sync` or the
environment's Python so another sync does not undo the repair.

## 2. Prepare and inspect the dataset

The dataset combines 2,499 source pairs from STIF-Indonesia with 106 manual pairs.
The team pins the external dataset to commit
`4bb2d90f7d03a35f24a366ba08f35a51cb305bd0`. See the
[dataset documentation](../data/README.md) for attribution and the MIT source license.

The committed data is ready to use. To reproduce its preparation in the training
environment, run:

```powershell
uv run --no-sync python scripts/prepare_dataset.py
uv run --no-sync python scripts/analyze_dataset.py
```

Preparation downloads the pinned source, removes unusual/control characters, fills
anonymized values consistently on both sides, detokenizes punctuation, capitalizes
targets, filters lengths, removes duplicates across splits, and caps unchanged
examples. The preparation seed is 42. Rebuilding writes the dataset and analysis
files; it is unnecessary when using the committed versions.

| Final split | STIF | Manual | Total |
|---|---:|---:|---:|
| Training | 2,003 | 96 | 2,099 |
| Held-out test | 354 | 10 | 364 |

Each JSONL row contains a user instruction and an assistant target:

```json
{"messages":[{"role":"user","content":"Ubah kalimat berikut ke Bahasa Indonesia baku:\ngw setuju bgt sama pendapat lo"},{"role":"assistant","content":"Saya sangat setuju dengan pendapatmu."}],"source":"manual"}
```

Five instruction phrasings are used. The assistant target contains the rewrite only.
The notebook renders messages with the `qwen3-instruct` chat template. The held-out
test file is used for evaluation rather than trainer input.

![Dataset sentence lengths](../data/analysis/length_hist.png)

Figure 1. The team's length analysis shows short sentences: median input length
12 words, maximum 35 words. In the recorded tokenized training run, the median
was 70 tokens and maximum 180, below the configured 1,024-token context.

![Frequent informal-to-formal replacements](../data/analysis/top_replacements.png)

Figure 2. Frequent replacements include `min` to `admin` and `yg` to `yang`.
Customer-service language dominates this dataset. Source targets sometimes retain
loanwords and lowercase proper names, so reference labels are not uniformly formal.
Full counts and cleaning evidence are in [data/analysis](../data/analysis/README.md).

## 3. Fine-tune and preserve the baseline

Start JupyterLab from the configured training environment:

```powershell
uv run --no-sync jupyter lab
```

Open `notebooks/finetune_qwen3_1.7b.ipynb`. Run its cells in order:

1. Import Unsloth before TRL/Transformers and load the base model in 4-bit form.
2. Apply the `qwen3-instruct` template.
3. Run **Baseline — output BEFORE fine-tuning** before attaching LoRA. This saves
   `outputs/before.json` for six held-out prompts.
4. Attach LoRA, render the training messages and check token lengths.
5. Configure training, check assistant-only loss labels, and run training.
6. Generate the same six prompts after training and save `outputs/after.json`.
7. Save the adapter and merged model in the notebook's export section.

| Setting | Notebook configuration |
|---|---|
| Base model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` |
| Fine-tuning | QLoRA, 4-bit base weights; LoRA rank 16, alpha 32, dropout 0 |
| LoRA targets | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Context | 1,024 tokens |
| Training | 3 epochs; learning rate 0.0002; `adamw_8bit` |
| Effective batch | Batch 1 with 8 gradient accumulation steps |
| Memory settings | Unsloth gradient checkpointing, `packing=False` |
| Windows preprocessing | `dataset_num_proc=1` |
| Reproducibility | Trainer/adapter seed 3407 |

Training only the adapters limits the number of updated parameters: the team
reported approximately 17.4 million trainable parameters, or 1% of the model.
This supports the small-GPU goal. Rank 16 and alpha 32 are the team's selected
configuration; no rank/alpha ablation is recorded, so they are not claimed optimal.

### Why Qwen3-1.7B and not a model from the brief's list

The brief's §3.2 is titled *Pilihan Model yang Direkomendasikan* — recommended models, not a
requirement. §1 scopes the project as fine-tuning a "Local Large Language Model (LLM) atau
model Generative AI lainnya", and the 100-point rubric in §4 has no criterion on model family
or size. The list itself is written for 8–16 GB VRAM, while the team's training GPU is a
6 GB RTX 4050 Laptop.

Qwen3-1.7B was chosen because it is dense and text-only (a plain QLoRA target), Apache-2.0,
shipped by Unsloth as its own 4-bit quant, and small enough that the whole run fits the 6 GB
budget — the recorded run below peaked at 1.87 GB VRAM. A 7–8B model from the same list would
not have fit that budget.

### Recorded training result

The team's 16 December run completed 789 steps in approximately 25.1 minutes,
reporting 1.87 GB peak VRAM. The first ten steps averaged loss 2.290; the last ten
averaged 0.162. The whole-run training loss was 0.414.

![Recorded QLoRA training loss](../results/loss_curve.png)

Figure 3. Training loss from the team's recorded run. Source:
[training results](../results/README.md) and
[trainer state](../results/trainer_state.json).

The falling loss shows fitting to training data. No validation loss was computed;
it does not establish generalization. The epoch-boundary decreases were noted by
the team as a possible memorization concern. Evaluate held-out outputs separately.

## 4. Export the model for local inference

The notebook saves the adapter to `outputs/lora_adapter/` and merges it into
`outputs/merged_16bit/`. Its direct GGUF export failed in the recorded native-Windows
run because of a long extraction path and a fallback OpenSSL installation problem.
Dafa subsequently converted the merged model on macOS with llama.cpp.

To reproduce that conversion, follow the [conversion guide](DEPLOYMENT.md) to
install llama.cpp and the converter's Python dependencies. The wrapper itself uses
the standard library; the underlying converter needs `gguf`, `numpy`, `safetensors`,
`torch` and `transformers`. With those tools available:

```powershell
python scripts/convert_to_gguf.py --check
python scripts/convert_to_gguf.py
```

The input must include the merged configuration, tokenizer files and weights in
`outputs/merged_16bit/`. The pipeline creates an intermediate f16 GGUF and quantizes
it to `outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf`. By default the wrapper removes
the intermediate after quantization.

For the documentation demo, Ali received this ready-made GGUF from the team.
The separate `merged_16bit.zip` was not needed or extracted for inference.
The local GGUF file is 1,107,407,008 bytes and has SHA256:

```text
6e6a391670013ca641457540413b77baa91c79a092c8f67c4a446b8a57c7a0b3
```

This matches the checksum in the team's [deployment record](../results/deployment.md).
That record lists 1,101,457,408 bytes; the local server reports the same number in
`/v1/models` under `meta.size`. The whole file on disk is 1,107,407,008 bytes,
as measured from the supplied GGUF. These are separately reported size fields;
this tutorial uses the whole-file measurement above and the matching SHA256 to
identify the export. Keep weights, downloaded runtimes and model ZIPs out of Git;
`outputs/` is already ignored.

## 5. Open the local Windows demo

Place the team's GGUF in `outputs/gguf/`. If reproducing Ali's setup, use the portable
Windows Vulkan archive from the official
[llama.cpp b13396 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13396).
Extract it to `outputs/runtime/llama-b13396-vulkan/`. Its archive SHA256 is:

```text
416cbbadab0596dfbde25fb93312e44baef6ba5b465de5d468741835198e7a31
```

The runtime and model are already present on Ali's laptop. For a fresh setup, download
`llama-b13396-bin-win-vulkan-x64.zip` from that release and extract it into the location
above. Check the executable and available devices:

```powershell
$server = (Get-ChildItem -LiteralPath outputs/runtime/llama-b13396-vulkan -Recurse -Filter llama-server.exe -File | Select-Object -First 1).FullName
& $server --version
& $server --list-devices
```

Ali's runtime reports build 13396, commit `1d6ca271c`, and identifies the RTX 3050 as
`Vulkan0`. On another machine, select the device name returned by `--list-devices`.

Start one server, leaving its terminal open:

```powershell
& $server --model "outputs/gguf/qwen3-1.7b-slang-baku-Q4_K_M.gguf" --host 127.0.0.1 --port 8081 --ctx-size 1024 --parallel 1 --jinja --chat-template chatml --gpu-layers 99 --device Vulkan0
```

This uses ChatML without a thinking preamble, matching the team's deployment
configuration. If the demo is already running, reuse it rather than starting a
second server on the same port. For a CPU run, omit `--device Vulkan0` and use
`--gpu-layers 0`; CPU performance was not measured in Ali's tests.

Open Chrome, Edge or another browser **on the same laptop**. Enter
`http://127.0.0.1:8081` in the address bar and press Enter. The terminal API uses
`http://127.0.0.1:8081/v1`.

![Local llama.cpp browser interface](../results/screenshots/ali/00-demo-home.png)

Figure 4. The local browser demo opened successfully. The address bar identifies
the localhost service and the composer identifies Qwen3 1.7B.

## 6. Test and evaluate the local model

### 6.1 Manual test procedure

Click **New** before each example. Send the instruction and sentence together,
on separate lines:

```text
Ubah kalimat berikut ke Bahasa Indonesia baku:
gw setuju bgt sama pendapat lo
```

Check meaning preservation, expansion of slang into standard wording, and whether
the response contains only the requested rewrite. Capture both the prompt and the
actual answer. Wording differences can be acceptable when meaning is preserved.
Record failures as well as successes.

The following are actual responses in Ali's latest browser screenshots. Browser
generation settings were not captured, so these are separate manual observations
from the temperature-0 terminal run.

| Test | Input | Actual browser response | Observation |
|---|---|---|---|
| Agreement | gw setuju bgt sama pendapat lo | Saya sangat setuju dengan pendapat kamu. | Meaning preserved; the main slang is expanded. |
| Negation | ngga berani, takut drivernya kena masalah | Tidak berani, takut pengemudinya kena masalah. | Negation and meaning preserved; `terkena masalah` would be a more formal phrasing. |
| Slang meaning | lagi bokek nih, akhir bulan | Saya sedang lelah, akhir bulan. | Meaning failure: `bokek` concerns lack of money, while `lelah` means tired. |

![Successful agreement rewrite](../results/screenshots/ali/01-successful-rewrite.png)

Figure 5. `gw`, `bgt` and `lo` are expanded while preserving agreement. The browser's
`pendapat kamu` and the notebook's `pendapatmu` are acceptable wording variants.

![Negation preserved in the driver example](../results/screenshots/ali/02-negation-test.png)

Figure 6. `Tidak berani` preserves the original negation, and `pengemudi` replaces
`driver`. The response does not reverse who is at risk of getting into trouble.

![Failed rewrite of bokek](../results/screenshots/ali/03-bokek-failure.png)

Figure 7. The displayed answer incorrectly interprets `bokek` as `lelah`. An example
target is `Saya sedang tidak punya uang karena sudah akhir bulan.` A fluent response
can still be semantically wrong. This selected set of three examples is not a
representative accuracy estimate; the prompts already exist in the held-out test set.

### 6.2 Reproduce the six-prompt terminal check

With the server running, open **Terminal > New Terminal** in VS Code and run:

```powershell
python scripts/eval_deployment.py --base-url http://127.0.0.1:8081/v1 --temperature 0 --no-save
```

This uses the existing evaluator and six prompts from `results/before.json`.
Its request settings are temperature 0, top-p 0.8 and a 256-token output limit.
`--no-save` prints outputs and summary metrics without creating another result file.
In the terminal, `GGUF` is the current server response and `NB` is the previously
saved fine-tuned notebook response. **NB is not the base-model output.**

![Ali's no-save terminal evaluation](../results/screenshots/ali/04-test-summary.png)

Figure 8. Ali's latest terminal rerun uses `--no-save` and displays all six prompt
outputs and the summary without writing a result file.

Six sample prompts were evaluated against the locally deployed fine-tuned model at
temperature 0. All six returned nonempty responses without thinking output. Mean
request latency was 0.1593 seconds in this run. These checks confirm response
generation, but do not establish overall language accuracy.

| Metric | Latest terminal screenshot |
|---|---:|
| Responses | 6 |
| Thinking-output count | 0 |
| Empty-output count | 0 |
| Mean / median request latency | 0.1593 / 0.1527 seconds |
| Mean / median reported decode speed | 117.78 / 118.37 tokens/second |

The server was already loaded. These short sequential requests are not a cold-start,
concurrency or long-input benchmark. Timings are specific to this run and hardware.

### 6.3 Team's existing full-test evidence

Dafa's earlier full evaluation covers all 364 held-out rows. The committed
[predictions](../results/gguf_test_predictions.json) and
[deployment record](../results/deployment.md) report no empty outputs, thinking leaks
or truncations. Exact reference match is 23/364 (6.32%). This is an exact-match
statistic, not semantic accuracy: acceptable paraphrases can differ from the reference.
The meaning error above also shows why nonempty answers alone are insufficient.

Those full-test measurements are the team's earlier run on Apple M4, not Ali's
latest Windows rerun. If another full check is needed, the existing evaluator can
print it without creating files:

```powershell
python scripts/eval_deployment.py --base-url http://127.0.0.1:8081/v1 --full-test --temperature 0 --no-save
```

## 7. Compare the recorded before and after results

The team's [training results](../results/README.md) already contain the six-prompt
comparison. Its raw evidence is [before.json](../results/before.json) and
[after.json](../results/after.json). These are earlier notebook results, generated
with temperature 0.7, top-p 0.8, top-k 20 and a 256-token output budget.

| Input | Earlier base-model behavior | Earlier fine-tuned answer |
|---|---|---|
| gw setuju bgt sama pendapat lo | Began a long English thinking response; the recorded run reached its token budget without a final rewrite. | Saya sangat setuju dengan pendapatmu. |
| ngga berani, takut drivernya kena masalah | Began a long English thinking response; the recorded run reached its token budget without a final rewrite. | Tidak berani, takut pengemudinya terkena masalah. |

All six saved baseline responses begin with `<think>`; none of the six saved
fine-tuned responses contains that block or is empty. This documents an observed
change in response behavior under the team's recorded setup. Ali's screenshots
separately show that the deployed fine-tuned model runs locally and can also fail
on meaning preservation.

No fresh base-model run was performed on Ali's laptop. The baseline spent its output
budget on thinking text, so this small comparison does not isolate a general
semantic-quality gain. A stronger future comparison should give both models
equivalent prompt/decoding conditions, control thinking behavior, and score meaning
and formality on a larger held-out sample.

## 8. Troubleshooting

| Symptom | Action and evidence |
|---|---|
| Browser cannot open the demo | Confirm the server terminal is running and that its listening port matches the browser URL. Use `http://127.0.0.1:8081`, not the `/v1` API path, for the chat page. |
| Port already in use | Reuse the intended existing server or choose a free port and update both browser URL and evaluator `--base-url`. The team's macOS run used 8081 because Docker occupied 8080. |
| GGUF not found | Check the actual filename under `outputs/gguf/`; model weights are not included in a Git clone. Obtain the team's export or complete the training/export steps. |
| `llama-server` not recognized | Use the executable's full path as in section 5, or pass it to `serve_local.py` with `--server`. |
| Model responds conversationally | Include the instruction line and newline before the sentence; use the documented ChatML template. Then check the actual output. |
| Fluent output has the wrong meaning | Record it as a quality failure. The `bokek` example is not fixed by declaring that the server returned a response. |
| Training reports no accelerator | Follow the Windows guide to check the CUDA driver and torch build. After a manual CUDA-wheel repair, avoid a sync that replaces it. |
| Training runs out of memory | The setup guide suggests a shorter context such as 512 while retaining batch 1. Record any changed configuration with the resulting run. |
| Native-Windows Triton/preprocessing errors | Check `dataset_num_proc=1`; if native training remains blocked, follow the existing WSL/Linux guide. |
| Direct Windows GGUF export fails | The team's documented workaround was to convert the already-saved merged model with llama.cpp on macOS, as described in section 4. |

The Windows GGUF-export failure and macOS port conflict come from the team's earlier
records. They were not new failures in Ali's browser session. Full platform-specific
instructions remain in [SETUP_WINDOWS.md](SETUP_WINDOWS.md),
[SETUP_LINUX.md](SETUP_LINUX.md) and [DEPLOYMENT.md](DEPLOYMENT.md).

## 9. Contributions and documentation status

| Member | Contribution described in the README |
|---|---|
| Moreno | Project setup, environment, notebook pipeline and platform guides |
| Davu | Dataset collection/cleaning, analysis, training configuration and results |
| Dafa | GGUF export, local serving and deployment verification |
| Ali | Manual demo tests, evaluation observations, screenshots and this tutorial |

AI session logs are kept in [logs](../logs/README.md), including
[Ali's sessions](../logs/ali/). The screenshots are presented in tutorial order:
demo opening, successful rewrite, negation example, meaning failure, terminal summary.

The tutorial has been checked against the committed dataset counts, notebook
configuration, trainer log, recorded before/after outputs and all five of Ali's
screenshots. Local file/image links and the syntax of the PowerShell blocks were
also checked. Installation, conversion and training were documented from the team's
existing work rather than rerun during this documentation review.

The README still leaves the separate Streamlit/Gradio interface decision pending.
Broader human evaluation and a fresh comparison that controls thinking behavior
would strengthen the quality evidence. No new training or fresh matched base-model
benchmark is claimed here.

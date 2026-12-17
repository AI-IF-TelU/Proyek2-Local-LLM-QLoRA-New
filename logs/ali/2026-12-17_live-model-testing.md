# First live model tests on Ali's Windows computer

- **Tool / model:** ChatGPT Codex assistant (exact assistant model version unavailable);
  local inference with the team's Qwen3-1.7B Q4_K_M GGUF and llama.cpp `b13396`.
- **Goal:** Run Ali's first local QA tests and save reproducible evidence.
- **User input:** Ali supplied local Downloads paths for
  `qwen3-1.7b-slang-baku-Q4_K_M.gguf` and `merged_16bit.zip`.
- **Preparation:** Verified the GGUF file header; copied the GGUF into the project's
  gitignored `outputs/gguf/`; checked that source and copy SHA256 match.
  The original files were retained. The merged model ZIP was not needed or extracted.
- **Model SHA256:** `6e6a391670013ca641457540413b77baa91c79a092c8f67c4a446b8a57c7a0b3`.
- **Server:** Started a hidden background `llama-server.exe` on `127.0.0.1:8081`,
  with Vulkan0 (NVIDIA RTX 3050 Laptop GPU), 99 GPU layers requested,
  context 1024, one slot, Jinja and the ChatML template. Health and model-list
  endpoints confirmed the server was ready and using the supplied model.
- **Smoke command:** `python -X utf8 scripts/eval_deployment.py --base-url http://127.0.0.1:8081/v1 --temperature 0 --output results/ali_live_smoke.json`
- **Smoke outcome:** Six complete, nonempty outputs, all with finish reason `stop`,
  no thinking output. Five are identical to the notebook's saved fine-tuned text;
  the other differs only in punctuation. This is not a human semantic accuracy score.
- **Full-test command:** `python -u -X utf8 scripts/eval_deployment.py --base-url http://127.0.0.1:8081/v1 --full-test --temperature 0 --output results/ali_live_full_test.json`
- **Full-test outcome:** 364 complete, nonempty responses; no thinking output;
  mean request latency 0.2838 seconds; 24/364 exact reference matches (6.59%).
  This exact-match figure is not a semantic accuracy score. The `bokek` meaning
  error from the earlier saved run was reproduced locally.
- **Audit command:** `python scripts/audit_saved_predictions.py --predictions results/ali_live_full_test.json --output results/ali_live_full_test_audit.json`
- **Audit outcome:** All eight structural checks passed. Generalized the audit's
  scope text so it correctly describes both historical and fresh prediction exports.
- **Evidence:** See `results/ali_live_test_report.md`, raw JSON exports and
  `results/ali_live_environment.json` for run details and limitations.
- **Baseline limitation:** A base model was not provided or run in this session.
  The merged ZIP and GGUF are fine-tuned artifacts, not a before-training baseline.
  Earlier committed baseline outputs remain historical evidence only.
- **User follow-up:** Review the language judgments and try the live demo personally.
  No commits or pushes were made.
- **Manual browser follow-up:** Ali supplied screenshots named
  `Screenshot 2026-12-17 081947.png`, `Screenshot 2026-12-17 082019.png` and
  `Screenshot 2026-12-17 082101.png`. Copied them unchanged into
  `results/screenshots/ali/` as `00-demo-home.png`, `01-successful-rewrite.png`
  and `02-bokek-failure.png`, verifying copy hashes. Added the images and captions
  to `results/ali_live_test_report.md`. The success response uses `pendapat kamu`;
  the manual `bokek` response is garbled and differs from the automated `lelah`
  response. Browser settings are not visible in the screenshots, so the manual
  results are documented separately from the temperature-0 automated tests.
- **Ali's terminal rerun:** Ali personally executed the smoke-test command with
  `--output results/ali_manual_smoke.json` and pasted the console output. Checked
  the actual export (2026-12-17 08:23:09 Jakarta time): six responses, all `stop`,
  no empty or thinking output, mean latency 0.1794 seconds and mean decode speed
  117.75 tokens/s. All six response texts match the first local smoke run. Added
  these as separate rerun measurements in the report.
- **Terminal screenshot:** Ali supplied `Screenshot 2026-12-17 082350.png`, showing
  all six prompt outputs, summary metrics and the saved result filename. Copied it
  unchanged to `results/screenshots/ali/03-test-summary.png`, verified the copy's
  SHA256 against the source, and embedded it with a caption in the QA report.
- **Later cleanup:** Ali requested documentation only and removal of unrequested
  extras. Moved the added audit script, separate JSON test exports, environment/audit
  JSONs and draft QA reports out of the repo into
  `%LOCALAPPDATA%/Temp/AliDocumentationCleanup-20261217/`. Earlier commands and file
  references describe session history. Retained the four screenshots and AI chat logs.
  Original tracked project files, the user's Downloads files and the local demo
  runtime/model were preserved. No replacement reports or scripts were created.
- **Demo redo and screenshot order:** Replaced the success screenshot with Ali's
  `Screenshot 2026-12-17 083018.png`, added the negation test from `083145`, and
  replaced the old garbled bokek result with the `083244` screenshot showing
  `Saya sedang lelah, akhir bulan.` This fails to preserve the money-related
  meaning. Corrected the documentation ordering to `00-demo-home.png`,
  `01-successful-rewrite.png`, `02-negation-test.png`, `03-bokek-failure.png`,
  `04-test-summary.png`. This is presentation order; the terminal screenshot
  was taken earlier at 08:23:50. Verified all five files against their original
  source screenshots by SHA256. Earlier filename references in this log are historical.
- **Latest terminal redo:** Ali reran the original evaluator with `--no-save`.
  Replaced `04-test-summary.png` with `Screenshot 2026-12-17 084412.png` and checked
  the source/copy hashes. The screenshot reports six responses, zero thinking or
  empty outputs, mean latency 0.1593 seconds and mean decode speed 117.78 tokens/s.
  The previous summary image referenced a JSON export that had been removed;
  the replacement displays a no-save run. No replacement JSON was created.
- **Tutorial writing:** Ali then asked the assistant to write the testing paragraph
  and manual findings and continue the documentation. Created the single main
  `docs/TUTORIAL.md`, linked it from the README, and incorporated existing dataset,
  notebook, training and deployment evidence alongside the five checked screenshots.
  Attributed the earlier baseline and full-test results to the team and documented
  limitations of the comparison. No audit scripts or extra result exports were recreated.
- **Documentation review:** Ali asked the assistant to check the tutorial directly.
  Inspected all five saved screenshots and matched the three manual responses and
  terminal metrics to the document. Recomputed split/source counts and training
  loss summaries from committed files; checked the notebook's quoted outputs.
  Confirmed GGUF SHA256 and clarified the separately reported API `meta.size` and
  whole-file disk size. Checked local Markdown links and parsed the PowerShell
  command blocks without executing installation/training commands. Removed chat-only
  wording from the tutorial and marked the tutorial/screenshots item complete in
  the README. No new result JSON, audit scripts, commits or pushes were created.
- **Publication request:** After the documentation review, Ali explicitly asked to
  commit and push the tutorial, README update, AI session logs and five screenshots
  to the existing GitHub repository. Verified that local `main` matched `origin/main`.
  Configured this repository's missing commit identity from Ali's connected GitHub
  account, using its noreply address. Model weights, downloaded runtime files and
  removed temporary audit/JSON artifacts are excluded from the documentation commit.

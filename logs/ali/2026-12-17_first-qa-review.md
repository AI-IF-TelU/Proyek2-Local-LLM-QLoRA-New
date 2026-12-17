# First QA review and local testing preparation

- **Tool / model:** ChatGPT Codex assistant; exact model version was not provided in the session.
- **Goal:** Start Ali's Technical Writer & QA Engineer work by checking available
  prerequisites and reviewing saved model outputs before a local live test.
- **Key prompts:** Ali asked what their role was, then asked to start testing.
  When asked about the fine-tuned GGUF, Ali said they could place the file in the project.
- **Assistant actions:** Read the README, assignment brief, Windows guide, evaluation
  scripts and deployment results. Checked local Python, model files, known local
  inference ports and available runtime commands. Created `outputs/gguf/` for the model.
- **Findings:** Python 3.12.10 is available. At the initial check, no GGUF was present
  in the project, no inference runtime was found on PATH, and ports 8080, 8081, 11434
  and 1234 had no listening server. Existing predictions cover 364 held-out examples.
  A saved answer incorrectly maps `bokek` (lacking money) to `lelah` (tired).
- **Artifacts:** `scripts/audit_saved_predictions.py`,
  `results/ali_saved_output_audit.json`, and `results/ali_qa_first_review.md`.
- **Reproduction:** Run `python scripts/audit_saved_predictions.py` from the repository root.
- **Audit outcome:** All eight structural checks passed for 364 saved outputs.
  Recomputed exact match is 23/364; it is not a human semantic-accuracy score.
- **Local runtime preparation:** Downloaded the official llama.cpp `b13396` Windows
  Vulkan archive into gitignored `outputs/runtime/llama-b13396-vulkan/` and verified
  its SHA256 against the GitHub release asset digest. Version/device checks succeeded;
  NVIDIA RTX 3050 Laptop GPU and Intel Iris Xe were detected. A server launch dry run
  succeeded with port 8081, ChatML and GPU offload. No server was started with a model.
- **Limit:** This session's saved-output review is AI-assisted and needs Ali's human
  confirmation. Reviewing the team's old predictions is not a fresh local model run.
  Live inference awaits the fine-tuned GGUF. No commits or pushes were made.
- **Later cleanup:** At Ali's request, moved the extra audit script, JSON exports
  and draft QA reports out of the repository into the temporary backup folder
  `%LOCALAPPDATA%/Temp/AliDocumentationCleanup-20261217/`. Earlier paths in this
  log describe historical session work. Screenshots and AI chat logs were retained
  for documentation.

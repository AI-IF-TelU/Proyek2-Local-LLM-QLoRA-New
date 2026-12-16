# Dataset

## Schema

JSONL — one JSON object per line, with a `messages` key:

```json
{"messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]}
```

Rules:

- roles always alternate `user` then `assistant`
- do **not** write `<think>` blocks — the `qwen3-instruct` chat template does not use them
- max 1024 tokens; longer rows are dropped automatically by the notebook

## Replacing the dataset

`sample_dataset.jsonl` is only a placeholder (20 ticket-triage examples). Replace its contents
with your custom-domain data, or change `DATA_PATH` in the notebook.

Data volume: the rubric grades whether the dataset meets a minimum size and includes a short
data analysis, so aim for ~300–1000 clean, varied examples.

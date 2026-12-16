# Dataset — Indonesian slang → formal Indonesian

**Case:** the fine-tuned model rewrites informal Indonesian (slang, abbreviations, chat
style) into formal Indonesian (*bahasa baku*), returning only the rewritten sentence.
The notebook's before/after cells compare the base Qwen3-1.7B with the fine-tuned model
on held-out sentences from `test.jsonl`.

Owner: Davu (Data Engineer & Prep Specialist).

## Files

| File | What it is |
|---|---|
| `train.jsonl` | 2,099 training rows — used by the notebook (`DATA_PATH`) |
| `test.jsonl` | 364 held-out rows — never trained on; source of the notebook's `EVAL_PROMPTS` |
| `raw/manual_pairs.tsv` | 106 hand-curated slang pairs (everyday / Gen-Z / campus / online shopping) |
| `raw/stif/` | STIF-Indonesia download (gitignored, recreated by the script) |
| `analysis/` | cleaning report, statistics and figures — see [`analysis/README.md`](analysis/README.md) |

Rebuild everything from scratch (standard library only, then matplotlib for the figures):

```bash
python scripts/prepare_dataset.py   # download + clean + merge + split -> train/test.jsonl
python scripts/analyze_dataset.py   # statistics + figures -> data/analysis/
```

Both scripts are deterministic (`SEED = 42`, STIF pinned to one commit), so a rebuild
produces the same files.

## Sources

1. **[STIF-Indonesia](https://github.com/haryoa/stif-indonesia)** (MIT License) — 2,499
   informal/formal sentence pairs from Indonesian customer-service tweets, from the paper
   *Semi-Supervised Low-Resource Style Transfer of Indonesian Informal to Formal Language
   with Iterative Forward-Translation* (Wibowo et al., 2020). Pinned to commit
   `4bb2d90f7d03a35f24a366ba08f35a51cb305bd0`; its `train` + `dev` splits go to our train
   set and its `test` split to our test set.
2. **`raw/manual_pairs.tsv`** — 106 pairs written by the team (drafted with an AI assistant,
   then checked by hand). STIF is mostly complaints to companies; these rows add everyday
   slang it lacks (`mager`, `gabut`, `otw`, `bucin`, `gercep`, `gue`/`lo`, `bokap`/`nyokap`).
   10 of them are held out in the test set.

## Schema

JSONL — one JSON object per line:

```json
{"messages": [{"role": "user", "content": "Ubah kalimat berikut ke Bahasa Indonesia baku:\ngw setuju bgt sama pendapat lo"}, {"role": "assistant", "content": "Saya sangat setuju dengan pendapatmu."}], "source": "manual"}
```

- `messages`: `user` then `assistant`. The user turn is one instruction line + a newline +
  the informal sentence; the assistant turn is only the formal sentence — no explanation.
- The instruction is picked at random from 5 phrasings (`INSTRUCTIONS` in
  `scripts/prepare_dataset.py`) so the model does not depend on one exact wording.
- `source`: `stif` or `manual`, used for analysis only. The notebook drops every column
  except `messages` when it builds the `text` column.
- No `<think>` blocks — the `qwen3-instruct` chat template does not use them.

## Cleaning steps

`scripts/prepare_dataset.py` applies, in order:

1. **Remove odd characters** — emoji, variation selectors, zero-width and control characters.
2. **Fill anonymisation tokens** — STIF replaces personal data with `xxxuserxxx`,
   `xxxnumberxxx`, `xxxdatexxx`, `xxxphonexxx`, etc. Each one is filled with a fictional
   value (e.g. `@cs_bantuan`, `12 Juni`, `081234567890`), the same value on both sides of
   the pair. Pairs where the two sides have a different number of tokens are dropped (97 rows).
3. **Detokenise** — STIF puts spaces around punctuation (`bisa - bisa .`); these are joined
   back (`bisa-bisa.`).
4. **Capitalise** the first letter of each sentence on the formal side (STIF is all lowercase).
5. **Length filter** — keep 3–60 words.
6. **De-duplicate** — on lowercased letters and digits, also across splits, so no test
   sentence appears in train.
7. **Cap unchanged rows** — at most 60 rows where input and output are the same, so the model
   learns not to over-edit already-formal text without that becoming the norm.

Exact counts per step are in `analysis/cleaning_report.json`.

## Known limitations

- Proper nouns from STIF stay lowercase (`bni`, `jne`, `malang`) — the source data is
  lowercase and we did not hand-correct 2,000+ rows.
- Some STIF targets keep English loanwords (`dear admin`, `follow up`) or are only partly
  formalised; we kept them because changing them would mean rewriting the source labels.
- Most STIF rows are customer-service tweets, so `min → admin` is by far the most common
  replacement (see `analysis/README.md`).

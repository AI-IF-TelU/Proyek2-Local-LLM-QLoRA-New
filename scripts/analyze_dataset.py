"""Short data analysis of data/train.jsonl and data/test.jsonl.

Writes to data/analysis/:
  stats.json             - counts, length statistics, top word replacements
  length_hist.png        - word-count distribution, informal vs formal
  top_replacements.png   - most frequent slang -> formal word replacements
  README.md              - human-readable summary (used in the tutorial)

Usage:  python scripts/analyze_dataset.py      (needs matplotlib)
"""

from __future__ import annotations

import difflib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "analysis"
TOP_N = 20


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        user, assistant = row["messages"][0]["content"], row["messages"][1]["content"]
        rows.append({
            "informal": user.split("\n", 1)[1],   # drop the instruction line
            "formal": assistant,
            "source": row["source"],
        })
    return rows


def words(text: str) -> list[str]:
    return re.findall(r"[0-9a-z]+(?:-[0-9a-z]+)*", text.lower())


def describe(values: list[int]) -> dict:
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.mean(values), 1),
        "max": max(values),
    }


def word_replacements(rows: list[dict]) -> Counter:
    """Count one-word -> one-or-two-word substitutions between informal and formal."""
    counts: Counter = Counter()
    for r in rows:
        a, b = words(r["informal"]), words(r["formal"])
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "replace" and i2 - i1 == 1 and 1 <= j2 - j1 <= 2:
                counts[(a[i1], " ".join(b[j1:j2]))] += 1
    return counts


def changed_ratio(rows: list[dict]) -> float:
    """Share of informal words that do not survive unchanged in the formal side."""
    total = kept = 0
    for r in rows:
        a, b = words(r["informal"]), words(r["formal"])
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        kept += sum(block.size for block in sm.get_matching_blocks())
        total += len(a)
    return round(1 - kept / total, 3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = load(DATA_DIR / "train.jsonl")
    test = load(DATA_DIR / "test.jsonl")
    every = train + test

    inf_len = [len(r["informal"].split()) for r in every]
    for_len = [len(r["formal"].split()) for r in every]
    unchanged = sum(words(r["informal"]) == words(r["formal"]) for r in train)
    replacements = word_replacements(train)
    vocab_inf = Counter(w for r in train for w in words(r["informal"]))
    vocab_for = Counter(w for r in train for w in words(r["formal"]))
    top = replacements.most_common(TOP_N)

    stats = {
        "rows": {"train": len(train), "test": len(test)},
        "by_source": {
            "train": dict(Counter(r["source"] for r in train)),
            "test": dict(Counter(r["source"] for r in test)),
        },
        "words_informal": describe(inf_len),
        "words_formal": describe(for_len),
        "train_unchanged_rows": unchanged,
        "train_changed_word_ratio": changed_ratio(train),
        "vocab_size": {"informal": len(vocab_inf), "formal": len(vocab_for)},
        "top_replacements": [{"from": a, "to": b, "count": c} for (a, b), c in top],
    }
    (OUT_DIR / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Figure 1: length distribution
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = range(0, max(inf_len + for_len) + 3, 2)
    ax.hist(inf_len, bins=bins, alpha=0.6, label="informal (input)")
    ax.hist(for_len, bins=bins, alpha=0.6, label="formal (target)")
    ax.set_xlabel("words per sentence")
    ax.set_ylabel("rows")
    ax.set_title("Sentence length — train + test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "length_hist.png", dpi=150)
    plt.close(fig)

    # Figure 2: top replacements
    labels = [f"{a} → {b}" for (a, b), _ in top][::-1]
    values = [c for _, c in top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(labels, values)
    ax.set_xlabel("occurrences in train")
    ax.set_title(f"Top {TOP_N} slang → formal word replacements")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "top_replacements.png", dpi=150)
    plt.close(fig)

    cleaning = json.loads((OUT_DIR / "cleaning_report.json").read_text(encoding="utf-8"))
    steps = cleaning["steps"]
    table = "\n".join(f"| `{k}` | {v} |" for k, v in steps.items())
    top_rows = "\n".join(f"| {a} | {b} | {c} |" for (a, b), c in top)
    wi, wf = stats["words_informal"], stats["words_formal"]

    (OUT_DIR / "README.md").write_text(f"""# Dataset analysis

Generated by `scripts/analyze_dataset.py` — do not edit by hand.

## Size

| Split | Rows | STIF | Manual |
|---|---:|---:|---:|
| train | {len(train)} | {stats['by_source']['train'].get('stif', 0)} | {stats['by_source']['train'].get('manual', 0)} |
| test | {len(test)} | {stats['by_source']['test'].get('stif', 0)} | {stats['by_source']['test'].get('manual', 0)} |

## Cleaning steps

Counts from `cleaning_report.json` (`*_input` = rows read, `*_drop_*` = rows removed):

| Step | Rows |
|---|---:|
{table}

## Sentence length (words, train + test)

| Side | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| informal (input) | {wi['min']} | {wi['median']} | {wi['mean']} | {wi['max']} |
| formal (target) | {wf['min']} | {wf['median']} | {wf['mean']} | {wf['max']} |

![length histogram](length_hist.png)

Sentences are short, so every row fits far below the notebook's 1024-token limit.

## How much the model has to change

- **{stats['train_changed_word_ratio'] * 100:.1f}%** of informal words do not survive
  unchanged into the formal sentence.
- **{unchanged}** train rows are already formal and stay as they are, so the model also
  learns not to over-edit.
- Vocabulary: {stats['vocab_size']['informal']} distinct informal words →
  {stats['vocab_size']['formal']} distinct formal words. Slang variants (`gak`, `ga`,
  `nggak`, `gk`) collapse into one formal word (`tidak`).

## Most frequent replacements

| Informal | Formal | Count |
|---|---|---:|
{top_rows}

![top replacements](top_replacements.png)
""", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

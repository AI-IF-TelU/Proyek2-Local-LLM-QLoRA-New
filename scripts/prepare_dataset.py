"""Build the slang -> formal Indonesian fine-tuning dataset.

Sources
-------
1. STIF-Indonesia (MIT License) - informal/formal sentence pairs from
   customer-service tweets. https://github.com/haryoa/stif-indonesia
   Pinned to commit STIF_COMMIT so the dataset is reproducible.
2. data/raw/manual_pairs.tsv - hand-curated everyday / Gen-Z slang pairs
   that STIF does not cover (campus, friends, online shopping).

Output
------
data/train.jsonl, data/test.jsonl   - `messages` format (see data/README.md)
data/analysis/cleaning_report.json  - how many rows each step dropped

Usage:  python scripts/prepare_dataset.py
Only the Python standard library is needed.
"""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
STIF_DIR = RAW_DIR / "stif"  # downloaded, gitignored
MANUAL_PATH = RAW_DIR / "manual_pairs.tsv"
ANALYSIS_DIR = DATA_DIR / "analysis"

STIF_COMMIT = "4bb2d90f7d03a35f24a366ba08f35a51cb305bd0"
STIF_URL = (
    "https://raw.githubusercontent.com/haryoa/stif-indonesia/"
    f"{STIF_COMMIT}/data/labelled/{{split}}.{{side}}"
)
STIF_SPLITS = ("train", "dev", "test")

SEED = 42
MIN_WORDS = 3
MAX_WORDS = 60
MAX_UNCHANGED = 60      # keep a few already-formal rows so the model learns not to over-edit
MANUAL_TEST_ROWS = 10   # hand-written rows held out for evaluation

# The user prompt = one of these instructions + a newline + the informal text.
# Several phrasings keep the model from depending on one exact wording.
INSTRUCTIONS = [
    "Ubah kalimat berikut ke Bahasa Indonesia baku:",
    "Tulis ulang kalimat ini dalam Bahasa Indonesia formal:",
    "Terjemahkan bahasa gaul berikut ke Bahasa Indonesia baku:",
    "Formalkan kalimat berikut:",
    "Perbaiki kalimat berikut agar sesuai kaidah Bahasa Indonesia baku:",
]

# STIF anonymises usernames, numbers, dates, etc. as xxx<kind>xxx tokens. We fill
# them with fictional values, using the same value on both sides of a pair.
PLACEHOLDERS = {
    "xxxuserxxx": [
        "@cs_bantuan", "@halo_admin", "@info_layanan", "@pusat_bantuan",
        "@layanan_pelanggan", "@admin_toko", "@care_center", "@tanya_cs",
    ],
    "xxxnumberxxx": ["2", "3", "4", "5", "7", "10", "12", "15", "24", "30"],
    "xxxdatexxx": ["3 Maret", "12 Juni", "20 Agustus", "5 Oktober", "17 Desember"],
    "xxxtimexxx": ["08.00", "10.30", "13.00", "16.45", "21.00"],
    "xxxpercentxxx": ["10%", "20%", "25%", "50%", "70%"],
    "xxxmoneyxxx": ["Rp10.000", "Rp25.000", "Rp50.000", "Rp150.000"],
    "xxxphonexxx": ["081234567890", "082198765432", "085711223344"],
    "xxxemailxxx": ["pelanggan@contoh.com", "user123@contoh.com"],
}


def download_stif() -> None:
    STIF_DIR.mkdir(parents=True, exist_ok=True)
    for split in STIF_SPLITS:
        for side in ("inf", "for"):
            dest = STIF_DIR / f"{split}.{side}"
            if dest.exists():
                continue
            url = STIF_URL.format(split=split, side=side)
            print(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as resp:
                dest.write_bytes(resp.read())


def load_stif(split: str) -> list[tuple[str, str]]:
    inf = (STIF_DIR / f"{split}.inf").read_text(encoding="utf-8").splitlines()
    frm = (STIF_DIR / f"{split}.for").read_text(encoding="utf-8").splitlines()
    assert len(inf) == len(frm), f"{split}: line count mismatch"
    return list(zip(inf, frm))


def load_manual() -> list[tuple[str, str]]:
    with MANUAL_PATH.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return [(r["informal"], r["formal"]) for r in reader]


def strip_odd_chars(text: str) -> str:
    """Drop emoji, variation selectors, zero-width and control characters."""
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Cs", "Co", "Mn", "So", "Sk"):
            continue
        out.append(ch)
    return "".join(out)


def detokenize(text: str) -> str:
    """Undo STIF's tokenisation: 'tidak bisa - bisa .' -> 'tidak bisa-bisa.'"""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', text)
    text = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", text)
    text = re.sub(r"([,.!?])\1+", r"\1", text)            # ',,' -> ','
    text = re.sub(r"^[,.;:!?\s]+", "", text)              # leading punctuation
    return text.strip()


def capitalize_sentences(text: str) -> str:
    """Capitalise the first letter of each sentence (formal side only)."""
    def up(m: re.Match) -> str:
        return m.group(1) + m.group(2).upper()
    return re.sub(r"(^|[.!?]\s+)([a-z])", up, text)


def fill_placeholders(inf: str, frm: str, rng: random.Random) -> tuple[str, str] | None:
    for token, pool in PLACEHOLDERS.items():
        n_inf, n_frm = inf.count(token), frm.count(token)
        if n_inf != n_frm:
            return None
        for _ in range(n_inf):
            value = rng.choice(pool)
            inf = inf.replace(token, value, 1)
            frm = frm.replace(token, value, 1)
    return inf, frm


def norm_key(text: str) -> str:
    """Key for duplicate / no-change detection: lowercase letters and digits only."""
    return re.sub(r"[^0-9a-z]+", " ", text.lower()).strip()


def clean_pairs(pairs, source: str, rng: random.Random, report: Counter):
    rows = []
    for inf, frm in pairs:
        report[f"{source}_input"] += 1
        inf, frm = strip_odd_chars(inf), strip_odd_chars(frm)
        filled = fill_placeholders(inf, frm, rng)
        if filled is None:
            report[f"{source}_drop_placeholder_mismatch"] += 1
            continue
        inf, frm = (detokenize(t) for t in filled)
        if source == "stif":
            frm = capitalize_sentences(frm)
        n_words = len(inf.split())
        if not inf or not frm:
            report[f"{source}_drop_empty"] += 1
            continue
        if n_words < MIN_WORDS:
            report[f"{source}_drop_too_short"] += 1
            continue
        if n_words > MAX_WORDS or len(frm.split()) > MAX_WORDS:
            report[f"{source}_drop_too_long"] += 1
            continue
        rows.append({"informal": inf, "formal": frm, "source": source})
    return rows


def dedupe(rows, seen: set[str], report: Counter, tag: str):
    """Drop rows whose informal text was already seen (also across splits)."""
    out = []
    for r in rows:
        key = norm_key(r["informal"])
        if key in seen:
            report[f"{tag}_drop_duplicate"] += 1
            continue
        seen.add(key)
        out.append(r)
    return out


def cap_unchanged(rows, limit: int, report: Counter, tag: str):
    out, kept = [], 0
    for r in rows:
        if norm_key(r["informal"]) == norm_key(r["formal"]):
            if kept >= limit:
                report[f"{tag}_drop_unchanged_over_cap"] += 1
                continue
            kept += 1
        out.append(r)
    return out


def to_message_row(r: dict, rng: random.Random) -> dict:
    prompt = f"{rng.choice(INSTRUCTIONS)}\n{r['informal']}"
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": r["formal"]},
        ],
        "source": r["source"],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    report: Counter = Counter()
    download_stif()

    stif_test = clean_pairs(load_stif("test"), "stif", rng, report)
    stif_train = clean_pairs(load_stif("train") + load_stif("dev"), "stif", rng, report)
    manual = clean_pairs(load_manual(), "manual", rng, report)

    rng.shuffle(manual)
    manual_test, manual_train = manual[:MANUAL_TEST_ROWS], manual[MANUAL_TEST_ROWS:]

    # Test rows are claimed first, so anything that also appears in test is
    # removed from train (no leakage into the before/after evaluation).
    seen: set[str] = set()
    test = dedupe(stif_test + manual_test, seen, report, "test")
    train = dedupe(stif_train + manual_train, seen, report, "train")
    train = cap_unchanged(train, MAX_UNCHANGED, report, "train")

    rng.shuffle(train)
    train_rows = [to_message_row(r, rng) for r in train]
    test_rows = [to_message_row(r, rng) for r in test]

    write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    write_jsonl(DATA_DIR / "test.jsonl", test_rows)

    summary = {
        "seed": SEED,
        "stif_commit": STIF_COMMIT,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "test_by_source": dict(Counter(r["source"] for r in test_rows)),
        "steps": dict(sorted(report.items())),
    }
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "cleaning_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

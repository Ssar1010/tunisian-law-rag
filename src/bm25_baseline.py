import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

CHUNKS = Path("data/processed/chunks.jsonl")   # built by build_chunks.py (ignored by Git)
QUESTIONS = Path("eval/questions.jsonl")

# A token = a run of Arabic letters (marks included), Latin letters (with accents), or digits.
TOKEN = re.compile(r"[\u0621-\u0652]+|[a-z\u00e0-\u00ff]+|\d+")
MARKS = re.compile(r"[\u064B-\u0652\u0640]")   # vowel marks, shadda, tatweel


def tokenize(text, level):
    """level 'raw': lowercase only. level 'norm': also light Arabic normalization."""
    text = text.lower()
    if level == "norm":
        text = MARKS.sub("", text)                    # remove vowel marks
        text = re.sub("[أإآٱ]", "ا", text)            # unify the alef variants
        text = text.replace("ى", "ي").replace("ة", "ه")  # alef maqsura -> ya, ta marbuta -> ha
    return TOKEN.findall(text)


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(level, chunks, questions):
    """Return (question id, language, rank of the first gold chunk or None)."""
    bm25 = BM25Okapi([tokenize(c["text"], level) for c in chunks])
    ids = [c["chunk_id"] for c in chunks]
    rows = []
    for q in questions:
        if not q["answerable"]:
            continue                                   # refusal is measured separately, later
        scores = bm25.get_scores(tokenize(q["question"], level))
        order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
        # Keep only chunks with a score above 0. Otherwise ties at 0 would be ranked
        # in file order and could put the gold chunk in the top k by pure luck.
        ranked = [ids[i] for i in order if scores[i] > 0]
        rank = next((r for r, cid in enumerate(ranked, 1) if cid in q["gold_chunks"]), None)
        rows.append((q["id"], q["lang"], rank))
    return rows


def summarize(name, rows):
    n = len(rows)
    if n == 0:
        return
    line = f"  {name:>3} n={n:2d}"
    for k in (1, 3, 5, 10):
        hits = sum(1 for _, _, r in rows if r is not None and r <= k)
        line += f"  R@{k}={hits}/{n}"
    mrr = sum(1 / r for _, _, r in rows if r) / n
    print(line + f"  MRR={mrr:.2f}")


chunks, questions = load(CHUNKS), load(QUESTIONS)
for level in ("raw", "norm"):
    rows = evaluate(level, chunks, questions)
    print(f"\n=== BM25, tokens: {level} ===")
    summarize("all", rows)
    summarize("ar", [r for r in rows if r[1] == "ar"])
    summarize("fr", [r for r in rows if r[1] == "fr"])
    print("  rank of the gold chunk per question (None = not retrieved):")
    print("  ", ", ".join(f"{qid}:{rank}" for qid, _, rank in rows))
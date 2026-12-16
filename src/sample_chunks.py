import json
import random
from collections import defaultdict
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")        # built by build_chunks.py
OUT = Path("data/processed/reading_sample.md")      # ignored by Git (contains legal text)
PER_LAW = 2                                         # articles sampled per law
MIN_CHARS = 150                                     # skip very short articles: poor question sources

rows = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]
by_law = defaultdict(list)
for r in rows:
    if len(r["text"]) >= MIN_CHARS:
        by_law[r["law_id"]].append(r)

random.seed(42)                                     # same sample every time
lines = []
for law, items in by_law.items():
    for r in random.sample(items, min(PER_LAW, len(items))):
        lines.append(f"## {r['chunk_id']} | {r['law_name']} | {r['article']}")
        lines.append(f"Context: {r['context']}")
        lines.append("")
        lines.append(r["text"])
        lines.append("")

OUT.write_text("\n".join(lines), encoding="utf-8")
print("wrote", OUT, "with", sum(1 for l in lines if l.startswith("## ")), "articles")
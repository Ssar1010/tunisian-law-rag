import json
import random
from collections import defaultdict
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
QUESTIONS = Path("eval/questions.jsonl")
OUT = Path("data/processed/reading_sample_3.md")   # ignored by Git (it contains legal text)

# How many NEW articles to draw per law. The banking law is big, so it gets more.
PER_LAW = {"law-2016-48": 4, "law-2016-71": 3, "law-2018-20": 2, "law-2018-52": 2,
           "decree-law-2011-117": 2, "law-2000-83": 2, "law-2009-69": 1}
MIN_CHARS = 150                      # very short articles make poor questions
EXCLUDE = {"law-2016-48#061"}        # used as an example in the chat: not part of the test

rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines()]
questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

# Articles already used by our 40 questions (answer or related article) are skipped.
used = {c for q in questions for c in q["gold_chunks"] + q["related_chunks"]} | EXCLUDE

by_law = defaultdict(list)
for r in rows:
    if r["law_id"] in PER_LAW and r["chunk_id"] not in used and len(r["text"]) >= MIN_CHARS:
        by_law[r["law_id"]].append(r)

random.seed(123)                     # the same sample every time
lines, count = [], 0
for law, n in PER_LAW.items():
    for r in random.sample(by_law[law], min(n, len(by_law[law]))):
        lines += [f"## {r['chunk_id']} | {r['law_name']} | {r['article']}",
                  f"Context: {r['context']}", "", r["text"], ""]
        count += 1

OUT.write_text("\n".join(lines), encoding="utf-8")
print("wrote", OUT, "with", count, "articles")
import json
from collections import Counter
from pathlib import Path

QUESTIONS = Path("eval/questions.jsonl")
CHUNKS = Path("data/processed/chunks.jsonl")      # built by build_chunks.py (ignored by Git)

chunk_ids = {json.loads(l)["chunk_id"] for l in CHUNKS.read_text(encoding="utf-8").splitlines()}
rows = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

problems = []
ids = [r["id"] for r in rows]
if len(ids) != len(set(ids)):
    problems.append("duplicate question ids")
for r in rows:
    for key in ("id", "lang", "question", "answerable", "gold_chunks", "related_chunks", "expected"):
        if key not in r:
            problems.append(f"{r.get('id')}: missing key {key}")
    if r["answerable"] and not r["gold_chunks"]:
        problems.append(f"{r['id']}: answerable but no gold chunk")
    if not r["answerable"] and r["gold_chunks"]:
        problems.append(f"{r['id']}: unanswerable but has a gold chunk")
    for cid in r["gold_chunks"] + r["related_chunks"]:
        if cid not in chunk_ids:
            problems.append(f"{r['id']}: chunk id not found: {cid}")

print("questions:", len(rows))
print("by language:", dict(Counter(r["lang"] for r in rows)))
print("answerable:", sum(r["answerable"] for r in rows),
      "| unanswerable:", sum(not r["answerable"] for r in rows))
laws = Counter(c.split("#")[0] for r in rows for c in r["gold_chunks"])
print("gold chunks per law:", dict(laws))
print("problems:", problems if problems else "none")
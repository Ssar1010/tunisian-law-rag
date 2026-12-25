import json
import sys
from pathlib import Path

import numpy as np

DIR = Path("data/processed")
key = sys.argv[1]                       # usage: python src\score_dense.py e5   or   bge

ids = json.loads((DIR / f"emb_{key}_full_ids.json").read_text(encoding="utf-8"))
docs = np.load(DIR / f"emb_{key}_full.npy")
queries = np.load(DIR / f"emb_{key}_queries.npy")
questions = [json.loads(l) for l in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(queries) == len(questions), "questions.jsonl changed since the vectors were made"

sims = queries @ docs.T                 # cosine similarity (vectors are normalized)

rows = []
for q, s in zip(questions, sims):
    if not q["answerable"]:
        continue
    ranked = [ids[i] for i in np.argsort(-s)]
    rank = next((r for r, cid in enumerate(ranked, 1) if cid in q["gold_chunks"]), None)
    rows.append((q["id"], q["lang"], rank))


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


print(f"=== {key} dense, article text only ===")
summarize("all", rows)
summarize("ar", [r for r in rows if r[1] == "ar"])
summarize("fr", [r for r in rows if r[1] == "fr"])
print("  rank of the gold chunk per question:")
print("  ", ", ".join(f"{qid}:{rank}" for qid, _, rank in rows))

top1 = {q["id"]: float(s.max()) for q, s in zip(questions, sims)}
ans = [top1[q["id"]] for q in questions if q["answerable"]]
una = [top1[q["id"]] for q in questions if not q["answerable"]]
print(f"\ntop-1 score, answerable: min={min(ans):.3f} mean={sum(ans) / len(ans):.3f} max={max(ans):.3f}")
print(f"top-1 score, unanswerable: min={min(una):.3f} max={max(una):.3f}")
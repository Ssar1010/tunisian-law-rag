import json
import sys
from pathlib import Path

import numpy as np

DIR = Path("data/processed")
QUESTIONS = Path("eval/questions.jsonl")
OUT = DIR / "dense_misses.md"       # ignored by Git (it contains legal text)

# Vectors saved by encode_e5.py and eval_dense.py (no model needed here).
ids = json.loads((DIR / "emb_e5_full_ids.json").read_text(encoding="utf-8"))
docs = np.load(DIR / "emb_e5_full.npy")
queries = np.load(DIR / "emb_e5_queries.npy")          # same order as eval/questions.jsonl
questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(queries) == len(questions), "questions.jsonl changed since eval_dense.py ran: rerun it"

chunks = {}
for line in (DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
    c = json.loads(line)
    chunks[c["chunk_id"]] = c

wanted = set(sys.argv[1:])                              # usage: python src\explain_dense.py q020 q023
lines = []
for i, q in enumerate(questions):
    if q["id"] not in wanted:
        continue
    sims = queries[i] @ docs.T                          # cosine similarity (vectors are normalized)
    order = np.argsort(-sims)                           # best first
    ranked = [ids[j] for j in order]
    gold = q["gold_chunks"][0]
    g_rank = ranked.index(gold) + 1
    g_score = float(sims[ids.index(gold)])
    print(f"{q['id']}: gold {gold} rank {g_rank} score {g_score:.3f} ({len(chunks[gold]['text'])} chars)")
    lines += [f"## {q['id']} ({q['lang']})", f"Question: {q['question']}",
              f"Expected: {q['expected']}", "",
              f"[GOLD] rank {g_rank} score {g_score:.3f} {gold}", chunks[gold]["text"], ""]
    for j in order[:3]:                                 # the three articles the model preferred
        cid = ids[j]
        print(f"   top: {cid} score {sims[j]:.3f} ({len(chunks[cid]['text'])} chars)")
        lines += [f"[TOP] {cid} score {sims[j]:.3f}", chunks[cid]["text"], ""]

OUT.write_text("\n".join(lines), encoding="utf-8")
print("wrote", OUT)
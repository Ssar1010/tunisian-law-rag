import json
import os
from pathlib import Path

# Work offline: the model is already in the local cache.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-large"
DIR = Path("data/processed")
QUESTIONS = Path("eval/questions.jsonl")

ids = json.loads((DIR / "emb_e5_full_ids.json").read_text(encoding="utf-8"))
docs = np.load(DIR / "emb_e5_full.npy")            # (465, 1024), already normalized
questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

model = SentenceTransformer(MODEL, device="cpu")
model.max_seq_length = 512
# e5 expects "query: " on questions (the articles got "passage: ").
queries = model.encode(["query: " + q["question"] for q in questions],
                       batch_size=8, normalize_embeddings=True, show_progress_bar=False)
np.save(DIR / "emb_e5_queries.npy", queries)        # saved, so we never encode them twice

sims = queries @ docs.T                             # cosine similarity (vectors are normalized)

# Rank of the first gold chunk for each ANSWERABLE question (refusal is analysed below).
rows = []
for q, s in zip(questions, sims):
    if not q["answerable"]:
        continue
    ranked = [ids[i] for i in np.argsort(-s)]       # best first
    rank = next((r for r, cid in enumerate(ranked, 1) if cid in q["gold_chunks"]), None)
    rows.append((q["id"], q["lang"], rank))


def summarize(name, rows):
    """Same metrics as the BM25 baseline, so the two results can be compared."""
    n = len(rows)
    if n == 0:
        return
    line = f"  {name:>3} n={n:2d}"
    for k in (1, 3, 5, 10):
        hits = sum(1 for _, _, r in rows if r is not None and r <= k)
        line += f"  R@{k}={hits}/{n}"
    mrr = sum(1 / r for _, _, r in rows if r) / n
    print(line + f"  MRR={mrr:.2f}")


print("=== e5-large dense, article text only ===")
summarize("all", rows)
summarize("ar", [r for r in rows if r[1] == "ar"])
summarize("fr", [r for r in rows if r[1] == "fr"])
print("  rank of the gold chunk per question:")
print("  ", ", ".join(f"{qid}:{rank}" for qid, _, rank in rows))

# Top-1 cosine score, answerable vs unanswerable: raw material for the refusal rule, later.
top1 = {q["id"]: (float(s.max()), ids[int(s.argmax())]) for q, s in zip(questions, sims)}
ans = [top1[q["id"]][0] for q in questions if q["answerable"]]
print(f"\ntop-1 score, answerable questions: min={min(ans):.3f} mean={sum(ans) / len(ans):.3f} max={max(ans):.3f}")
print("top-1 score, unanswerable questions:")
for q in questions:
    if not q["answerable"]:
        score, cid = top1[q["id"]]
        print(f"   {q['id']}: {score:.3f} -> {cid}")
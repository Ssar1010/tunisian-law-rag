import json
import os
import sys
import time
from pathlib import Path

# Work offline: the model is already in the local cache.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "BAAI/bge-reranker-v2-m3"
FIRST = "e5"          # first-stage retriever, whose saved vectors we reuse
TOP_K = 10            # candidates given to the reranker (fixed in advance, not tuned)
BATCH = 8
DIR = Path("data/processed")

# Usage: python src\rerank_eval.py [N]   -> with N, only a timing test on the first N questions
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

chunks = {}
for line in (DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
    c = json.loads(line)
    chunks[c["chunk_id"]] = c
questions = [json.loads(l) for l in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ids = json.loads((DIR / f"emb_{FIRST}_full_ids.json").read_text(encoding="utf-8"))
assert ids == list(chunks), "the vectors do not follow the order of chunks.jsonl"
docs = np.load(DIR / f"emb_{FIRST}_full.npy")
queries = np.load(DIR / f"emb_{FIRST}_queries.npy")
assert len(queries) == len(questions), "questions.jsonl changed since the vectors were made"
if limit:
    questions = questions[:limit]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
model.eval()
# XLM-R style position ids start at 2, so the usable length is max_position_embeddings - 2.
max_len = min(1024, model.config.max_position_embeddings - 2)
print("max_position_embeddings:", model.config.max_position_embeddings, "-> max_length used:", max_len)


def rerank(question, cand_ids):
    """Raw relevance scores (logits) of the question against each candidate article."""
    pairs = [[question, chunks[cid]["text"]] for cid in cand_ids]
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), BATCH):
            enc = tok(pairs[i:i + BATCH], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
            scores += model(**enc).logits.view(-1).float().tolist()
    return scores


results, e5_order, n_pairs, t0 = {}, {}, 0, time.time()
for i, q in enumerate(questions):
    order = np.argsort(-(queries[i] @ docs.T))          # first-stage ranking, best first
    e5_order[q["id"]] = [ids[j] for j in order]
    cand = e5_order[q["id"]][:TOP_K]
    results[q["id"]] = list(zip(cand, rerank(q["question"], cand)))
    n_pairs += len(cand)
    print(f"  {q['id']} done ({time.time() - t0:.0f} s)", flush=True)
dt = time.time() - t0
print(f"reranked {n_pairs} pairs in {dt:.0f} s ({dt / n_pairs:.2f} s per pair)")
if limit:
    print(f"rough estimate for all 40 questions: {dt / n_pairs * 400 / 60:.0f} min")
    sys.exit()

(DIR / f"rerank_{FIRST}_top{TOP_K}.json").write_text(json.dumps(results), encoding="utf-8")


def final_list(qid):
    """Reranked top-K first, then the rest of the first-stage list unchanged."""
    ranked = [cid for cid, _ in sorted(results[qid], key=lambda t: -t[1])]
    return ranked + e5_order[qid][TOP_K:]


def rank_of_gold(lst, q):
    return next((r for r, cid in enumerate(lst, 1) if cid in q["gold_chunks"]), None)


def summarize(name, rows):
    n = len(rows)
    line = f"  {name:>3} n={n:2d}"
    for k in (1, 3, 5, 10):
        line += f"  R@{k}={sum(1 for _, _, r in rows if r is not None and r <= k):2d}"
    print(line + f"  MRR={sum(1 / r for _, _, r in rows if r) / n:.2f}")


answerable = [q for q in questions if q["answerable"]]
before = [(q["id"], q["lang"], rank_of_gold(e5_order[q["id"]], q)) for q in answerable]
after = [(q["id"], q["lang"], rank_of_gold(final_list(q["id"]), q)) for q in answerable]
for title, rows in (("e5 alone (regression test: must equal the committed result)", before),
                    (f"e5 + reranker on the top {TOP_K}", after)):
    print(f"\n=== {title} ===")
    summarize("all", rows)
    summarize("ar", [r for r in rows if r[1] == "ar"])
    summarize("fr", [r for r in rows if r[1] == "fr"])
print("  rank of the gold chunk after reranking:")
print("  ", ", ".join(f"{qid}:{r}" for qid, _, r in after))

better = sum(1 for b, a in zip(before, after) if (a[2] or 10**6) < (b[2] or 10**6))
worse = sum(1 for b, a in zip(before, after) if (a[2] or 10**6) > (b[2] or 10**6))
print(f"\nvs e5 alone: better on {better} questions, worse on {worse}, same on {len(after) - better - worse}")

# Exploratory: the best reranker score per question, answerable vs unanswerable.
top = {qid: max(s for _, s in lst) for qid, lst in results.items()}
ans = [top[q["id"]] for q in answerable]
print(f"\nbest reranker score, answerable: min={min(ans):.2f} mean={sum(ans) / len(ans):.2f} max={max(ans):.2f}")
print("best reranker score, unanswerable:")
for q in questions:
    if not q["answerable"]:
        print(f"   {q['id']}: {top[q['id']]:.2f}")
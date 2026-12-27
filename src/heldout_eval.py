import gc
import json
import os
import sys
import time
from pathlib import Path

# Work offline: both models are already in the local cache.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DIR = Path("data/processed")
RESULT = Path("eval/results/heldout_e5_rerank.txt")
E5, RERANKER = "intfloat/multilingual-e5-large", "BAAI/bge-reranker-v2-m3"
TOP_K, BATCH = 10, 8          # frozen settings, the same as in rerank_eval.py

# The test is meant to run ONCE. A second run needs --force, and the README must say so.
if RESULT.exists() and "--force" not in sys.argv:
    sys.exit(f"{RESULT} already exists: the held-out test runs once. (--force to redo it.)")

lines = []


def out(text=""):
    """Print on screen and keep the line for the result file."""
    print(text)
    lines.append(text)


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


chunks = {c["chunk_id"]: c for c in load(DIR / "chunks.jsonl")}
ids = json.loads((DIR / "emb_e5_full_ids.json").read_text(encoding="utf-8"))
assert ids == list(chunks), "the vectors do not follow the order of chunks.jsonl"
docs = np.load(DIR / "emb_e5_full.npy")
questions = load(Path("eval/heldout_questions.jsonl"))
practice = load(Path("eval/questions.jsonl"))
saved = np.load(DIR / "emb_e5_queries.npy")

# ---- Step 1: first search with e5 ----
t0 = time.time()
e5 = SentenceTransformer(E5, device="cpu")
e5.max_seq_length = 512
# 3 practice questions go along, only to check that this run encodes exactly like before.
texts = ["query: " + q["question"] for q in questions + practice[:3]]
vecs = e5.encode(texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False)
qvecs, check = vecs[:len(questions)], vecs[len(questions):]
diff = float(np.abs(check - saved[:3]).max())
assert diff < 1e-3, f"e5 does not encode like before (difference {diff}): stop and ask"
del e5
gc.collect()                                       # free the memory before loading the reranker
print(f"first search ready in {time.time() - t0:.0f} s")

first = {}
for q, v in zip(questions, qvecs):
    order = np.argsort(-(docs @ v))                # best first
    first[q["id"]] = [ids[j] for j in order]

# ---- Step 2: the reranker sorts the top 10 ----
tok = AutoTokenizer.from_pretrained(RERANKER)
model = AutoModelForSequenceClassification.from_pretrained(RERANKER)
model.eval()
max_len = min(1024, model.config.max_position_embeddings - 2)


def rerank(question, cand_ids):
    pairs = [[question, chunks[cid]["text"]] for cid in cand_ids]
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), BATCH):
            enc = tok(pairs[i:i + BATCH], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
            scores += model(**enc).logits.view(-1).float().tolist()
    return scores


reranked = {}
for q in questions:
    cand = first[q["id"]][:TOP_K]
    reranked[q["id"]] = sorted(zip(cand, rerank(q["question"], cand)), key=lambda t: -t[1])
    print(f"  {q['id']} done ({time.time() - t0:.0f} s)", flush=True)


def final_list(qid):
    """Reranked top 10 first, then the rest of the e5 list unchanged."""
    return [cid for cid, _ in reranked[qid]] + first[qid][TOP_K:]


def rank_of(lst, q):
    return next((r for r, cid in enumerate(lst, 1) if cid in q["gold_chunks"]), None)


answerable = [q for q in questions if q["answerable"]]
before = [(q["id"], q["lang"], rank_of(first[q["id"]], q)) for q in answerable]
after = [(q["id"], q["lang"], rank_of(final_list(q["id"]), q)) for q in answerable]


def summarize(name, rows):
    n = len(rows)
    line = f"  {name:>3} n={n:2d}"
    for k in (1, 3, 5, 10):
        line += f"  R@{k}={sum(1 for _, _, r in rows if r is not None and r <= k):2d}"
    out(line + f"  MRR={sum(1 / r for _, _, r in rows if r) / n:.2f}")


out("\n=== HELD-OUT TEST (20 new questions, 16 with an answer) ===")
out(f"pipeline: {E5} first search, top {TOP_K} sorted by {RERANKER}")
out(f"sanity check: largest difference with the saved e5 question vectors = {diff:.6f}")
for title, rows in (("e5 alone", before), (f"e5 + reranker on the top {TOP_K}", after)):
    out(f"\n=== {title} ===")
    summarize("all", rows)
    summarize("ar", [r for r in rows if r[1] == "ar"])
    summarize("fr", [r for r in rows if r[1] == "fr"])
out("\nrank of the right article (e5 alone -> after reranker):")
out("   " + ", ".join(f"{b[0]}:{b[2]}->{a[2]}" for b, a in zip(before, after)))

INF = 10 ** 6
better = sum(1 for b, a in zip(before, after) if (a[2] or INF) < (b[2] or INF))
worse = sum(1 for b, a in zip(before, after) if (a[2] or INF) > (b[2] or INF))
out(f"\nvs e5 alone: better on {better}, worse on {worse}, same on {len(after) - better - worse}")
inside = sum(1 for b in before if b[2] is not None and b[2] <= TOP_K)
out(f"right article inside the e5 top {TOP_K} for {inside} of {len(answerable)} questions "
    "(the reranker can only reorder these)")

out("\nquestions with NO answer in the laws (information only, no threshold is chosen here):")
for q in questions:
    if not q["answerable"]:
        cid, score = reranked[q["id"]][0]
        out(f"   {q['id']}: best reranker score {score:.2f}, best article {cid}, "
            f"listed as related: {cid in q['related_chunks']}")
ans_best = [reranked[q["id"]][0][1] for q in answerable]
out(f"best reranker score on questions with an answer: min {min(ans_best):.2f}, max {max(ans_best):.2f}")

(DIR / "heldout_rankings.json").write_text(
    json.dumps({qid: [[cid, s] for cid, s in lst] for qid, lst in reranked.items()}), encoding="utf-8")
RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\nsaved:", RESULT)
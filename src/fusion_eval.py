import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DIR = Path("data/processed")
K = 60          # common RRF default; NOT tuned on our questions

# Same tokenizer as the "raw" variant of bm25_baseline.py (copied, because importing that
# file would re-run it). The BM25 row below must reproduce the baseline numbers.
TOKEN = re.compile(r"[\u0621-\u0652]+|[a-z\u00e0-\u00ff]+|\d+")


def tokenize(text):
    return TOKEN.findall(text.lower())


chunks = [json.loads(l) for l in (DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
questions = [json.loads(l) for l in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ids = [c["chunk_id"] for c in chunks]

vecs = {}
for key in ("e5", "bge"):
    # The vectors must follow the order of chunks.jsonl, or every rank would be wrong.
    assert json.loads((DIR / f"emb_{key}_full_ids.json").read_text(encoding="utf-8")) == ids, key
    docs, queries = np.load(DIR / f"emb_{key}_full.npy"), np.load(DIR / f"emb_{key}_queries.npy")
    assert len(queries) == len(questions), "questions.jsonl changed since the vectors were made"
    vecs[key] = (docs, queries)

bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])


def ranked_lists(i, question):
    """The ranked list of chunk ids (best first) from each single system."""
    out = {}
    scores = bm25.get_scores(tokenize(question))
    order = np.argsort(-scores, kind="stable")
    out["bm25"] = [ids[j] for j in order if scores[j] > 0]   # zero-score chunks are not ranked
    for key, (docs, queries) in vecs.items():
        out[key] = [ids[j] for j in np.argsort(-(queries[i] @ docs.T))]
    return out


def rrf(lists):
    """Reciprocal rank fusion of several ranked lists."""
    score = {}
    for lst in lists:
        for rank, cid in enumerate(lst, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (K + rank)
    return sorted(score, key=score.get, reverse=True)


METHODS = {
    "bm25": ["bm25"], "e5": ["e5"], "bge": ["bge"],
    "rrf bm25+e5 (planned)": ["bm25", "e5"],
    "rrf bm25+bge (planned)": ["bm25", "bge"],
    "rrf e5+bge (exploratory)": ["e5", "bge"],
    "rrf bm25+e5+bge (exploratory)": ["bm25", "e5", "bge"],
}

results = {m: [] for m in METHODS}
for i, q in enumerate(questions):
    if not q["answerable"]:
        continue                                      # refusal is not measured here
    lists = ranked_lists(i, q["question"])
    for m, parts in METHODS.items():
        ranked = lists[parts[0]] if len(parts) == 1 else rrf([lists[p] for p in parts])
        rank = next((r for r, cid in enumerate(ranked, 1) if cid in q["gold_chunks"]), None)
        results[m].append((q["id"], q["lang"], rank))


def summarize(rows):
    n = len(rows)
    line = f"n={n:2d}"
    for k in (1, 3, 5, 10):
        line += f"  R@{k}={sum(1 for _, _, r in rows if r is not None and r <= k):2d}"
    return line + f"  MRR={sum(1 / r for _, _, r in rows if r) / n:.2f}"


for m, rows in results.items():
    print(f"\n{m}")
    for name, sub in (("all", rows), ("ar", [r for r in rows if r[1] == "ar"]),
                      ("fr", [r for r in rows if r[1] == "fr"])):
        print(f"   {name:>3} {summarize(sub)}")
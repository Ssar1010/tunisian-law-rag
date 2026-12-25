import json
import os
import sys
import time
from pathlib import Path

# Work offline: the models are already in the local cache.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from sentence_transformers import SentenceTransformer

# key -> (model name, prefix for articles, prefix for questions, max tokens we allow)
MODELS = {
    "e5": ("intfloat/multilingual-e5-large", "passage: ", "query: ", 512),
    # BGE-M3 needs no prefix. 1024 is above our longest chunk (837 tokens), so nothing is
    # cut; the cap only bounds memory use.
    "bge": ("BAAI/bge-m3", "", "", 1024),
}
BATCH = 8
DIR = Path("data/processed")

key = sys.argv[1]                      # usage: python src\encode_dense.py bge [--force]
name, doc_prefix, query_prefix, max_len = MODELS[key]
out_docs = DIR / f"emb_{key}_full.npy"
if out_docs.exists() and "--force" not in sys.argv:
    sys.exit(f"{out_docs} already exists: refusing to overwrite (add --force to redo).")

rows = [json.loads(l) for l in (DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
questions = [json.loads(l) for l in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

t0 = time.time()
model = SentenceTransformer(name, device="cpu")
model.max_seq_length = max_len
print(f"model loaded in {time.time() - t0:.0f} s")

t1 = time.time()
docs = model.encode([doc_prefix + r["text"] for r in rows], batch_size=BATCH,
                    normalize_embeddings=True, show_progress_bar=True)
print(f"encoded {len(rows)} chunks in {time.time() - t1:.0f} s, shape {docs.shape}")

t2 = time.time()
queries = model.encode([query_prefix + q["question"] for q in questions], batch_size=BATCH,
                       normalize_embeddings=True, show_progress_bar=False)
print(f"encoded {len(questions)} questions in {time.time() - t2:.0f} s, shape {queries.shape}")

np.save(out_docs, docs)
np.save(DIR / f"emb_{key}_queries.npy", queries)
(DIR / f"emb_{key}_full_ids.json").write_text(json.dumps([r["chunk_id"] for r in rows]), encoding="utf-8")
print("saved vectors for", key)
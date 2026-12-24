import json
import os
import sys
import time
from pathlib import Path

# Work offline: the model is already in the local cache, so nothing else gets downloaded.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-large"
PREFIX = "passage: "        # e5 expects this prefix on every document
BATCH = 8                   # small batches keep memory low on an 8 GB laptop
CHUNKS = Path("data/processed/chunks.jsonl")
OUT_DIR = Path("data/processed")

# Usage: python src\encode_e5.py [N]  -> encode only N evenly spaced chunks (a timing test)
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines()]
if limit:
    step = len(rows) // limit
    rows = rows[::step][:limit]           # evenly spaced: a mix of short and long articles
tag = f"test{limit}" if limit else "full"  # a test file never overwrites the full one

t0 = time.time()
model = SentenceTransformer(MODEL, device="cpu")
model.max_seq_length = 512                 # e5's limit; the 4 longer chunks are cut here
print(f"model loaded in {time.time() - t0:.0f} s")

# Text only, like the BM25 baseline, so the comparison is fair. Adding the law name
# and chapter title to the text is a separate experiment for later.
texts = [PREFIX + r["text"] for r in rows]
t1 = time.time()
vectors = model.encode(texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=True)
dt = time.time() - t1

print(f"encoded {len(rows)} chunks in {dt:.0f} s ({dt / len(rows):.2f} s per chunk)")
print("shape:", vectors.shape, vectors.dtype, f"{vectors.nbytes / 1e6:.1f} MB")
if limit:
    print(f"rough estimate for all 465 chunks: {dt / len(rows) * 465 / 60:.0f} min")

np.save(OUT_DIR / f"emb_e5_{tag}.npy", vectors)
(OUT_DIR / f"emb_e5_{tag}_ids.json").write_text(
    json.dumps([r["chunk_id"] for r in rows]), encoding="utf-8")
print("saved:", OUT_DIR / f"emb_e5_{tag}.npy")
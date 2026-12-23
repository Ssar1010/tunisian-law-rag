import json
from pathlib import Path

from transformers import AutoTokenizer

CHUNKS = Path("data/processed/chunks.jsonl")   # built by build_chunks.py (ignored by Git)
rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines()]

# (model name, prefix the model expects on documents, its input limit in tokens)
MODELS = [
    ("BAAI/bge-m3", "", 8192),
    ("intfloat/multilingual-e5-large", "passage: ", 512),
]

for name, prefix, limit in MODELS:
    tok = AutoTokenizer.from_pretrained(name)        # downloads only the tokenizer files
    lengths = [len(tok(prefix + r["text"])["input_ids"]) for r in rows]
    ranked = sorted(zip(lengths, [r["chunk_id"] for r in rows]), reverse=True)
    over = sum(1 for n in lengths if n > limit)
    print(f"\n{name}: chunks={len(rows)} mean={sum(lengths) / len(lengths):.0f} "
          f"max={ranked[0][0]} limit={limit} over_limit={over}")
    for n, cid in ranked[:5]:                        # the 5 longest chunks, to see the margin
        print(f"   {cid}: {n} tokens")
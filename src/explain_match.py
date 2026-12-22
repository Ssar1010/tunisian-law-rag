import json
import sys
from pathlib import Path

# Reuse the tokenizer from the baseline. Importing runs the baseline once and prints its output; ignore it.
from bm25_baseline import tokenize

CHUNKS = Path("data/processed/chunks.jsonl")
QUESTIONS = Path("eval/questions.jsonl")

qid = sys.argv[1]                                  # usage: python src\explain_match.py q014
chunks = {}
for line in CHUNKS.read_text(encoding="utf-8").splitlines():
    c = json.loads(line)
    chunks[c["chunk_id"]] = c
q = next(json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if qid in l)

q_tokens = set(tokenize(q["question"], "raw"))
print("question tokens:", len(q_tokens))
for cid in q["gold_chunks"]:
    c_tokens = set(tokenize(chunks[cid]["text"], "raw"))
    shared = q_tokens & c_tokens
    print(f"\ngold {cid}: shares {len(shared)} tokens ->", sorted(shared))
    print("question tokens NOT in the gold chunk:", sorted(q_tokens - c_tokens))
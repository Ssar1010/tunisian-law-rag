import json
from collections import Counter
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
NEW = Path("eval/heldout_questions.jsonl")
OLD = Path("eval/questions.jsonl")
OUT = Path("data/processed/heldout_review.md")   # ignored by Git (it contains legal text)


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


chunks = {c["chunk_id"]: c for c in load(CHUNKS)}
new, old = load(NEW), load(OLD)

# Checks 1 to 4: simple mistakes that would spoil the test.
problems = []
if len({q["id"] for q in new}) != len(new):
    problems.append("duplicate question ids")
for q in new:
    for cid in q["gold_chunks"] + q["related_chunks"]:
        if cid not in chunks:
            problems.append(f"{q['id']}: unknown chunk {cid}")
    if q["answerable"] == (not q["gold_chunks"]):
        problems.append(f"{q['id']}: 'answerable' and 'gold_chunks' do not agree")
old_ids = {q["id"] for q in old}
problems += [f"{q['id']} is also in questions.jsonl" for q in new if q["id"] in old_ids]
old_gold = {c for q in old for c in q["gold_chunks"]}
overlap = [c for q in new for c in q["gold_chunks"] if c in old_gold]

print("questions:", len(new), "| by language:", dict(Counter(q["lang"] for q in new)))
print("answerable:", sum(q["answerable"] for q in new), "| unanswerable:", sum(not q["answerable"] for q in new))
print("problems:", problems if problems else "none")
print("gold articles already used in the practice questions (must be 0):", len(overlap))

# Keyword check for the 4 questions with no answer. Arabic is not printed (the terminal
# garbles it): we print only counts and chunk ids.
CHECKS = {"q117": ["السكوت"], "q118": ["كلفة دراسة"], "q119": ["ذات مسؤولية محدودة"],
          "q120": ["الضريبة على الشركات", "نسبة الضريبة"]}
print("\nkeyword check (chunks that contain the word):")
for qid, words in CHECKS.items():
    for i, w in enumerate(words, 1):
        hits = [cid for cid, c in chunks.items() if w in c["text"]]
        print(f"  {qid} word {i}: {len(hits)} chunks {hits[:12]}")

# The reading file: one block per question.
lines = []
for q in new:
    lines += [f"## {q['id']} ({q['lang']}) answerable={q['answerable']}",
              f"Question: {q['question']}", f"Expected: {q['expected']}"]
    for cid in q["gold_chunks"] + q["related_chunks"]:
        tag = "ARTICLE THAT ANSWERS" if cid in q["gold_chunks"] else "RELATED ARTICLE (no answer inside)"
        c = chunks[cid]
        lines += ["", f"[{tag}] {cid} | {c['law_name']} | {c['article']}", c["text"]]
    lines.append("")
OUT.write_text("\n".join(lines), encoding="utf-8")
print("\nwrote", OUT)
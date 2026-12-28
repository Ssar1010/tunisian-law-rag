import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = "gemini-3.1-flash-lite"       # exact name from the live list (no alias, no preview)
IDS = ["q001", "q004", "q007", "q003", "q008", "q006", "q018"]   # 5 with an answer, 2 without
TOP_N = 3                             # articles given to the model
DIR = Path("data/processed")
OUT_MD = DIR / "llm_dev7.md"          # the answers, to read in VS Code (ignored by Git)
OUT_TXT = Path("eval/results/llm_dev7_gemini-3.1-flash-lite.txt")   # numbers only, no legal text

SYSTEM = (
    "You answer questions about Tunisian law using ONLY the articles provided below.\n"
    "Rules:\n"
    "1. Use only the provided articles. Never use outside knowledge.\n"
    "2. Answer in the same language as the question (Arabic or French).\n"
    "3. If the articles do not contain the answer, set found to false and say briefly that the "
    "provided articles do not contain it. If an article says that a figure or condition is set by a "
    "decree or order that is not provided, say so and do not invent the figure.\n"
    "4. If you find the answer, give it briefly and precisely, and list in sources the ids of the "
    "articles you used (the ids are in square brackets).\n"
    "5. Reply with one JSON object only, with exactly these keys: "
    '"found" (true or false), "answer" (string), "sources" (list of article ids).'
)


def build_prompt(question, articles):
    blocks = [f"[{c['chunk_id']}] {c['law_name']} - {c['article']}\n{c['text']}" for c in articles]
    return "ARTICLES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def parse(text):
    """Return the JSON object of the reply, or None. Tolerates ```json fences and text around it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and "found" in data else None


load_dotenv()
key = os.getenv("GEMINI_API_KEY", "").strip()
if not key:
    sys.exit("No key found: write GEMINI_API_KEY=... in the .env file and save it.")
if not (DIR / "rerank_e5_top10.json").exists():
    sys.exit("data/processed/rerank_e5_top10.json is missing: it comes from src/rerank_eval.py.")
client = OpenAI(api_key=key, base_url=BASE_URL, max_retries=0, timeout=120)

chunks = {}
for line in (DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
    c = json.loads(line)
    chunks[c["chunk_id"]] = c
questions = {}
for line in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        q = json.loads(line)
        questions[q["id"]] = q
ranked = json.loads((DIR / "rerank_e5_top10.json").read_text(encoding="utf-8"))

md, report = [], []
stats = {"ans": 0, "ans_found": 0, "gold_cited": 0, "bad_ids": 0, "unans": 0, "refused": 0, "failed": 0}
print(f"model: {MODEL} | {len(IDS)} questions | {TOP_N} articles each\n")

for qid in IDS:
    q = questions[qid]
    pairs = sorted(ranked[qid], key=lambda t: -t[1])      # best reranker score first
    top = [chunks[cid] for cid, _ in pairs[:TOP_N]]
    given = {c["chunk_id"] for c in top}

    reply, error, t0 = None, None, time.time()
    for attempt in (1, 2):                                # one more try after a short wait if the server is busy
        try:
            reply = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": build_prompt(q["question"], top)}],
                reasoning_effort="low",
            )
            error = None
            break
        except Exception as e:
            status = getattr(e, "status_code", None)
            error = f"{type(e).__name__} status {status}: {str(e)[:200]}".replace("\n", " ")
            if attempt == 1 and status in (429, 500, 503):
                time.sleep(15)
                continue
            break
    seconds = time.time() - t0

    head = f"{qid} {q['lang']} answerable={q['answerable']}"
    if reply is None:
        stats["failed"] += 1
        report.append(f"{head} | FAILED | {error}")
        md += [f"## {qid} ({q['lang']}) FAILED", error, ""]
        print(report[-1])
        time.sleep(5)
        continue

    text = (reply.choices[0].message.content or "").strip()
    data = parse(text)
    usage = reply.usage
    tokens = f"{getattr(usage, 'prompt_tokens', None)}+{getattr(usage, 'completion_tokens', None)}"
    if data is None:
        stats["failed"] += 1
        report.append(f"{head} | PARSE FAILED | {seconds:.1f} s | tokens {tokens}")
        md += [f"## {qid} ({q['lang']}) PARSE FAILED", text, ""]
    else:
        found = data.get("found") is True
        cited = [str(s).strip().strip("[]").strip() for s in (data.get("sources") or [])]
        bad = [s for s in cited if s not in chunks]       # ids that do not exist at all
        stats["bad_ids"] += len(bad)
        if q["answerable"]:
            stats["ans"] += 1
            stats["ans_found"] += found
            gold_cited = any(g in cited for g in q["gold_chunks"])
            stats["gold_cited"] += gold_cited
            gold_given = any(g in given for g in q["gold_chunks"])
            verdict = f"found={found} gold_in_context={gold_given} gold_cited={gold_cited} bad_ids={len(bad)}"
        else:
            stats["unans"] += 1
            stats["refused"] += (not found)
            verdict = f"found={found} refused={not found} bad_ids={len(bad)}"
        report.append(f"{head} | {verdict} | cited={cited} | {seconds:.1f} s | tokens {tokens}")
        md += [f"## {qid} ({q['lang']}) answerable={q['answerable']}",
               f"Question: {q['question']}", f"Expected: {q['expected']}",
               f"Articles given: {sorted(given)}", "", f"Model answer: {data.get('answer')}",
               f"Model sources: {cited}", f"found: {found}", ""]
    print(report[-1])
    time.sleep(5)                                         # stay under a free per-minute limit

summary = (f"\nwith an answer: {stats['ans']} | found: {stats['ans_found']} | gold article cited: {stats['gold_cited']}"
           f"\nwithout an answer: {stats['unans']} | refused correctly: {stats['refused']}"
           f"\ninvented article ids: {stats['bad_ids']} | failed calls: {stats['failed']}")
print(summary)
report.append(summary)
OUT_MD.write_text("\n".join(md), encoding="utf-8")
OUT_TXT.write_text("\n".join(report) + "\n", encoding="utf-8")
print("\nwrote", OUT_MD, "and", OUT_TXT)
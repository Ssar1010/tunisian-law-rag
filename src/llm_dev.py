import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROMPT_VERSION = "v4"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = "gemini-3.1-flash-lite"       # exact name from the live list (no alias, no preview)
TOP_N = 3                             # articles given to the model
DIR = Path("data/processed")
FIRST7 = ["q001", "q004", "q007", "q003", "q008", "q006", "q018"]

mode = sys.argv[1] if len(sys.argv) > 1 else "7"      # usage: python src\llm_dev.py 7 | all | ablate
if mode not in ("7", "all", "ablate"):
    sys.exit("usage: python src\\llm_dev.py 7   or   all   or   ablate")
OUT_MD = DIR / f"llm_dev_{PROMPT_VERSION}_{mode}.md"                    # answers to read (ignored by Git)
OUT_TXT = Path(f"eval/results/llm_dev_{PROMPT_VERSION}_{mode}.txt")     # numbers only, no legal text

SYSTEM = (
    "You answer questions about Tunisian law using ONLY the articles provided below.\n"
    "Rules:\n"
    "1. Use only the provided articles. Never use outside knowledge.\n"
    "2. Answer in the same language as the question (Arabic or French).\n"
    "3. Roles: the person asking is the user ('you'). If the user is an employee, call the employer "
    "'your employer' (مؤجرك / votre employeur), never 'your company'. Do not give the user a role that "
    "the question does not give.\n"
    "4. If an article gives a general rule and an exception, state both: first the rule, then the exception "
    "and its exact condition. If an article lists categories (for example persons or cases), name all of them.\n"
    "5. Decrees: if an article you use says that a figure, ceiling, condition or procedure is set by a decree, "
    "order or decision (for example 'بأمر حكومي'), add one sentence saying that it is set by a government "
    "decree that is not provided. Never guess it.\n"
    "6. found: set found to true ONLY if at least one provided article directly states the rule, condition, "
    "figure, duration or procedure that answers the exact question asked. If the articles only concern a related "
    "subject (another violation, another authority, another situation), or only say that a decree sets the "
    "answer, or do not contain it, set found to false.\n"
    "7. When found is false: say in one or two sentences what is missing. Do NOT describe or summarize other "
    "provisions of the law, and never write that the law 'only' or 'solely' says something: you have seen only "
    "some of its articles. If an article points to a decree that is not provided, you may say so.\n"
    "8. Copy numbers, durations and amounts exactly as written in the articles.\n"
    "9. When found is true, mention the article number and the law in your answer text (for example: article 8 "
    "of law no. 20 of 2018).\n"
    "10. In French answers use these terms: مؤسسة ناشئة = startup; علامة المؤسسة الناشئة = label Startup; "
    "أمر حكومي = décret gouvernemental; كراس شروط = cahier des charges; مجلة = code; الفصل = article. "
    "Never translate 'المؤسسة الناشئة' as 'institution'.\n"
    "11. Be brief: at most 4 sentences. Do not give advice that goes beyond the articles.\n"
    "12. Reply with one JSON object only, with exactly these keys: "
    '"found" (true or false), "answer" (string), "sources" (list of the ids of the articles you used; '
    "the ids are in square brackets)."
)
PROMPT_ID = hashlib.sha1(SYSTEM.encode("utf-8")).hexdigest()[:8]

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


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


def numbers(text):
    """Digit strings of a text. '5.000' and '5 000' both become '5000'."""
    text = text.translate(ARABIC_DIGITS)
    text = re.sub(r"(?<=\d)[.,\s](?=\d{3}(?!\d))", "", text)
    return set(re.findall(r"\d+", text))


def lang_ok(text, lang):
    """Rough check: an Arabic question must get mostly Arabic letters, a French one almost none."""
    arabic = len(re.findall(r"[\u0621-\u064A]", text))
    latin = len(re.findall(r"[A-Za-z\u00c0-\u00ff]", text))
    if arabic + latin == 0:
        return False
    share = arabic / (arabic + latin)
    return share > 0.5 if lang == "ar" else share < 0.2


def decree_note_missing(answer, cited, chunks):
    """Rough and noisy flag: a cited article says 'by decree / by order', but the answer does not mention one."""
    needs = any(re.search(r"بأمر|بمقتضى أمر|بقرار", chunks[cid]["text"]) for cid in cited if cid in chunks)
    says = re.search(r"أمر|قرار|décret|arrêté|ordonnance|décision", answer)
    return bool(needs and not says)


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


def best_first(qid):
    """The 10 candidates of the reranker, best score first."""
    return [cid for cid, _ in sorted(ranked[qid], key=lambda t: -t[1])]


def gold_in_top(qid):
    q = questions[qid]
    return q["answerable"] and any(g in best_first(qid)[:TOP_N] for g in q["gold_chunks"])


def articles_for(qid):
    """Articles given to the model. In 'ablate' mode the right article is taken out of the list."""
    q = questions[qid]
    cands = best_first(qid)
    if mode == "ablate":
        cands = [cid for cid in cands if cid not in q["gold_chunks"]]
    return [chunks[cid] for cid in cands[:TOP_N]]


if mode == "7":
    ids = FIRST7
elif mode == "all":
    ids = list(questions)
else:
    ids = [qid for qid in questions if gold_in_top(qid)]

S = {"ans": 0, "in_ctx": 0, "found": 0, "cited": 0, "cited_in_ctx": 0, "ctx_miss": 0, "ctx_miss_refused": 0,
     "unans": 0, "refused": 0, "num_flags": 0, "decree_flags": 0, "bad_ids": 0, "lang_bad": 0, "failed": 0,
     "abl_total": 0, "abl_found": 0}
md, report = [], []
print(f"model {MODEL} | prompt {PROMPT_VERSION} ({PROMPT_ID}) | mode {mode} | {len(ids)} questions | {TOP_N} articles each\n")

for qid in ids:
    q = questions[qid]
    top = articles_for(qid)
    given = {c["chunk_id"] for c in top}
    prompt = build_prompt(q["question"], top)
    allowed = numbers(prompt)                                   # numbers of the articles and of the question

    reply, error, t0 = None, None, time.time()
    for attempt in (1, 2):                                      # one more try after a wait if the server is busy
        try:
            reply = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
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
        S["failed"] += 1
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
        S["failed"] += 1
        report.append(f"{head} | PARSE FAILED | {seconds:.1f} s | tokens {tokens}")
        md += [f"## {qid} ({q['lang']}) PARSE FAILED", text, ""]
    else:
        found = data.get("found") is True
        answer = str(data.get("answer") or "")
        cited = [str(s).strip().strip("[]").strip() for s in (data.get("sources") or [])]
        bad = [s for s in cited if s not in chunks]             # ids that do not exist at all
        extra = sorted(numbers(answer) - allowed)               # numbers that are in no article and not in the question
        ok_lang = lang_ok(answer, q["lang"])
        dflag = found and decree_note_missing(answer, cited, chunks)
        S["bad_ids"] += len(bad)
        S["num_flags"] += bool(extra)
        S["lang_bad"] += (not ok_lang)
        S["decree_flags"] += dflag
        if mode == "ablate":
            S["abl_total"] += 1
            S["abl_found"] += found
            verdict = f"found={found} (right article REMOVED: found=False is the correct behavior)"
        elif q["answerable"]:
            S["ans"] += 1
            S["found"] += found
            gold_given = any(g in given for g in q["gold_chunks"])
            gold_cited = any(g in cited for g in q["gold_chunks"])
            S["in_ctx"] += gold_given
            S["cited"] += gold_cited
            S["cited_in_ctx"] += (gold_given and gold_cited)
            if not gold_given:
                S["ctx_miss"] += 1
                S["ctx_miss_refused"] += (not found)
            verdict = f"found={found} gold_in_prompt={gold_given} gold_cited={gold_cited}"
        else:
            S["unans"] += 1
            S["refused"] += (not found)
            verdict = f"found={found} refused={not found}"
        flags = (f"numbers_not_in_prompt={extra} lang_ok={ok_lang} bad_ids={len(bad)} "
                 f"decree_note_missing={dflag}")
        report.append(f"{head} | {verdict} | cited={cited} | {flags} | {seconds:.1f} s | tokens {tokens}")

        # The reading file: the question, my summary of the right answer, the right article, the model answer.
        shown = q["gold_chunks"] if q["answerable"] else q["related_chunks"]
        md += [f"## {qid} ({q['lang']}) answerable={q['answerable']}", f"Question: {q['question']}",
               f"Expected: {q['expected']}", ""]
        for cid in shown:
            if q["answerable"]:
                label = "RIGHT ARTICLE (REMOVED from the prompt)" if mode == "ablate" else "RIGHT ARTICLE"
            else:
                label = "RELATED ARTICLE"
            md += [f"[{label}] {cid} | {chunks[cid]['article']}", chunks[cid]["text"], ""]
        md += [f"Articles given to the model: {sorted(given)}", f"Model answer: {answer}",
               f"Model sources: {cited}", f"found: {found}", f"CHECK: {flags}", ""]
    print(report[-1])
    time.sleep(5)                                               # stay under the free limit of 15 requests per minute

head_line = f"prompt {PROMPT_VERSION} ({PROMPT_ID}) | model {MODEL} | mode {mode} | {TOP_N} articles per question | {time.strftime('%Y-%m-%d')}"
if mode == "ablate":
    summary = [
        "", head_line,
        f"questions tested, with the right article REMOVED from the prompt: {S['abl_total']}",
        f"model said found=False (correct): {S['abl_total'] - S['abl_found']}",
        f"model said found=True: {S['abl_found']} (read these by hand: it can be fine if another article really answers)",
        f"invented article ids: {S['bad_ids']} | answers in the wrong language: {S['lang_bad']} | failed calls: {S['failed']}",
    ]
else:
    summary = [
        "", head_line,
        f"with an answer: {S['ans']} | right article in the prompt: {S['in_ctx']} | found: {S['found']} | "
        f"right article cited: {S['cited']} (when it was in the prompt: {S['cited_in_ctx']} of {S['in_ctx']})",
        f"with an answer but the right article NOT in the prompt: {S['ctx_miss']} | of these, the model said not found: {S['ctx_miss_refused']}",
        f"without an answer: {S['unans']} | refused: {S['refused']}",
        f"answers with a number that is not in the prompt (check by hand): {S['num_flags']}",
        f"answers that may miss a decree note (noisy flag, check by hand): {S['decree_flags']}",
        f"invented article ids: {S['bad_ids']} | answers in the wrong language: {S['lang_bad']} | failed calls: {S['failed']}",
    ]
print("\n".join(summary))
OUT_MD.write_text("\n".join(md), encoding="utf-8")
OUT_TXT.write_text("\n".join(report + summary) + "\n", encoding="utf-8")
print("\nwrote", OUT_MD, "and", OUT_TXT)
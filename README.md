# Tunisian Law Assistant

A bilingual (Arabic/French) RAG assistant for Tunisian law. Goal: answer
questions, cite the exact article, and refuse when the corpus has no answer.

**Status: work in progress.** The data pipeline, the evaluation set, a BM25
baseline and dense retrieval with multilingual-e5-large exist. There is no
LLM answer generation or app yet.

## What exists
- **Data pipeline** (`src/parse_laws.py`, `src/build_chunks.py`): parses 7
  Arabic laws (domain: creating and financing a business) into 465
  article-level chunks with stable IDs. Handles 3 heading styles, removes
  footnotes and signatures, and neutralizes quoted articles of other laws so
  they cannot be cited as articles of the law itself.
- **Data audit** (`data/README.md`): source, unverified licence status,
  repealed or excluded laws, and known issues.
- **Evaluation set** (`eval/questions.jsonl`): 40 hand-written questions
  (21 Arabic, 19 French; 33 answerable, 7 not answerable from the corpus).
  Each answerable question has one gold article, checked by a script.
- **BM25 baseline** (`src/bm25_baseline.py`) and **dense retrieval**
  (`src/encode_e5.py`, `src/eval_dense.py`, model: intfloat/multilingual-e5-large,
  article text only). Raw results are in `eval/results/`.

## Retrieval results (33 answerable questions)
Number of questions whose gold article is ranked in the top 5, and MRR.

| Questions | n | BM25 Recall@5 | e5-large Recall@5 | BM25 MRR | e5-large MRR |
|---|---|---|---|---|---|
| Arabic | 17 | 11/17 | 16/17 | 0.49 | 0.77 |
| French | 16 | 0/16 | 15/16 | 0.00 | 0.67 |
| All | 33 | 11/33 | 31/33 | 0.25 | 0.72 |

- BM25 cannot match French questions to Arabic articles (no shared words).
  The multilingual embedding model can.
- With 33 questions, one question moves a score by about 3 points. Treat the
  figures as indicative.
- Each question has a single gold article; another article may also answer it.
- Questions 1-21 were written before any retrieval was run. Questions 22-40
  were written after a first BM25 run on the 17 answerable questions among
  1-21, to cover the laws with few questions. No question was edited after
  seeing retrieval results.
- The 4 chunks longer than 512 tokens (of 465) are cut by e5. None of them is
  a gold or related chunk of the current questions.

## Refusal: open problem
The top-1 cosine score does not separate answerable from unanswerable
questions (answerable: 0.782-0.889; unanswerable: 0.771-0.878). A score
threshold would catch only 2 of the 7 unanswerable questions in this set.
Several of them retrieve the right article but ask for a figure that a
government decree, absent from the corpus, defines. Refusal will have to come
from the answer generation step, and will be measured there.

## Planned
- Extend the evaluation set (target: 50 answerable + 10 unanswerable).
- Compare BGE-M3, then dense vs hybrid (BM25 + dense) search, then reranking.
- LLM answers that cite the article and refuse when the corpus has no answer.
- Streamlit app (chat page + evaluation page), deployed on Hugging Face Spaces.

## Limits
- The texts are laws as originally published, not consolidated, and stop
  around 2019-2020. Many details are left to government decrees that are not
  in the corpus.
- Licence of the source texts is unverified; the texts are not included in
  this repository. See `data/README.md`.
- Only the Arabic text published in the Journal Officiel (JORT) is authentic.
- The repository does not yet document how to rebuild the environment from
  scratch (`requirements.txt` is out of date).

## Disclaimer
This project is not legal advice.
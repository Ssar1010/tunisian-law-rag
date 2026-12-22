# Tunisian Law Assistant

A bilingual (Arabic/French) RAG assistant for Tunisian law. Goal: answer
questions, cite the exact article, and refuse when the corpus has no answer.

**Status: work in progress.** The data pipeline, the evaluation set and a
first search baseline exist. There is no embedding search, LLM or app yet.

## What exists
- **Data pipeline** (`src/parse_laws.py`, `src/build_chunks.py`): parses 7
  Arabic laws (domain: creating and financing a business) into 465
  article-level chunks with stable IDs. Handles 3 heading styles, removes
  footnotes and signatures, and neutralizes quoted articles of other laws so
  they cannot be cited as articles of the law itself.
- **Data audit** (`data/README.md`): source, unverified licence status,
  repealed or excluded laws, and known issues.
- **Evaluation set** (`eval/questions.jsonl`): 21 hand-written questions
  (12 Arabic, 9 French; 17 answerable, 4 not answerable from the corpus). Each
  answerable question has a gold article, checked by a script.
- **BM25 baseline** (`src/bm25_baseline.py`, results in `eval/results/`).

## First measured result (BM25, 17 answerable questions)
| | n | Recall@5 | MRR |
|---|---|---|---|
| Arabic questions | 9 | 8/9 | 0.64 |
| French questions | 8 | 0/8 | 0.00 |

The French result is expected: the corpus is Arabic and BM25 matches shared
words only. Cross-lingual retrieval is what the next step (multilingual
embeddings) will be tested on. With 17 questions, one question moves a score
by about 6 points, so these numbers are indicative only.

## Planned
- Complete the evaluation set (50 answerable + 10 unanswerable questions).
- Embeddings (BGE-M3 vs multilingual-e5), dense vs hybrid search, reranking.
- LLM answers that cite the article and refuse when the corpus has no answer.
- Streamlit app (chat page + evaluation page), deployed on Hugging Face Spaces.

## Limits
- The texts are laws as originally published, not consolidated, and stop
  around 2019-2020. Many details are left to government decrees that are not
  in the corpus.
- Licence of the source texts is unverified; the texts are not included in
  this repository. See `data/README.md`.
- Only the Arabic text published in the Journal Officiel (JORT) is authentic.

## Disclaimer
This project is not legal advice.
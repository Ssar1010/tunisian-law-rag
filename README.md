# Tunisian Law Assistant

A bilingual (Arabic/French) RAG assistant for Tunisian law. Goal: answer
questions, cite the exact article, and refuse when the corpus has no answer.

**Status: work in progress.** The data pipeline, two evaluation sets and the
retrieval experiments (BM25, two multilingual embedding models, rank fusion,
a reranker) exist, and a held-out test was run once. There is no LLM answer
generation or app yet.

## What exists
- **Data pipeline** (`src/parse_laws.py`, `src/build_chunks.py`): parses 7
  Arabic laws (domain: creating and financing a business) into 465
  article-level chunks with stable IDs. Handles 3 heading styles, removes
  footnotes and signatures, and neutralizes quoted articles of other laws so
  they cannot be cited as articles of the law itself.
- **Data audit** (`data/README.md`): source, unverified licence status,
  repealed or excluded laws, and known issues.
- **Development questions** (`eval/questions.jsonl`): 40 hand-written
  questions (21 Arabic, 19 French; 33 answerable, 7 not answerable from the
  corpus). Each answerable question has one gold article, checked by a script.
- **Held-out questions** (`eval/heldout_questions.jsonl`): 20 more questions
  (10 Arabic, 10 French; 16 answerable, 4 not answerable), committed before
  any retrieval was run on them (commits d856e77 and f5c3792).
- **Retrieval experiments** (`src/bm25_baseline.py`, `src/encode_dense.py`,
  `src/score_dense.py`, `src/fusion_eval.py`, `src/rerank_eval.py`,
  `src/heldout_eval.py`): BM25, intfloat/multilingual-e5-large, BAAI/bge-m3,
  reciprocal rank fusion and the reranker BAAI/bge-reranker-v2-m3, all on the
  article text only. Raw results are in `eval/results/`.
  - **Experiment log** (`docs/EXPERIMENTS.md`): one line per experiment with
  its result file, commit and decision.

## Results on the 33 development questions
Gold article ranked in the top k (counts out of 33) and MRR.

| Method | R@1 | R@3 | R@5 | MRR | MRR Arabic (17) | MRR French (16) |
|---|---|---|---|---|---|---|
| BM25 | 7 | 9 | 11 | 0.25 | 0.49 | 0.00 |
| e5-large (dense) | 19 | 28 | 31 | 0.72 | 0.77 | 0.67 |
| BGE-M3 (dense) | 21 | 27 | 28 | 0.74 | 0.74 | 0.73 |
| RRF BM25 + e5 | 16 | 26 | 28 | 0.64 | 0.65 | 0.64 |
| RRF BM25 + BGE-M3 | 16 | 27 | 27 | 0.64 | 0.61 | 0.67 |
| RRF e5 + BGE-M3 (exploratory) | 20 | 29 | 30 | 0.73 | 0.79 | 0.66 |
| RRF all three (exploratory) | 15 | 27 | 28 | 0.63 | 0.66 | 0.60 |
| e5 + reranker on the top 10 | 25 | 31 | 31 | 0.85 | 0.83 | 0.88 |

- Both dense models are far above BM25, mainly because BM25 cannot match
  French questions to Arabic articles (no shared words).
- e5 and BGE-M3 are not distinguishable here: BGE-M3 ranks the gold article
  higher on 7 questions, e5 on 9, and 17 tie.
- Equal-weight rank fusion with BM25 lowered MRR (0.72 and 0.74 down to
  0.64). Fusing the two dense models gave no clear gain. The fusion constant
  (60) was not tuned.
- Reranking the top 10 of e5 with BAAI/bge-reranker-v2-m3 raised R@1 from 19
  to 25 and MRR from 0.72 to 0.85 (better on 10 questions, worse on 1, same
  on 22). Most of the gain is on French questions (R@1 from 8 to 13 of 16).
  This met a rule fixed before the run (at least +3 at R@1 without losing at
  R@3). Two questions stay missed, because their gold article is outside the
  top 10 of e5.
- Cost of the reranker: 1.18 s per question-article pair in one full run on
  an 8 GB CPU laptop, so about 12 s per question with 10 candidates.
- The questions were written to avoid the articles' wording, which favours
  embeddings. The value of BM25 for exact terms (law names, rare words) is
  not tested by these sets.
- With 33 questions, one question moves a score by about 3 points; differences
  of one or two questions are noise. These questions were looked at many
  times, so the numbers are likely a little optimistic.
- Each question has a single gold article; another article may also answer it.
- Questions 1-21 were written before any retrieval was run. Questions 22-40
  were written after a first BM25 run on the 17 answerable questions among
  1-21, to cover the laws with few questions. No question was edited after
  seeing retrieval results.
- Encoding the 465 articles on an 8 GB CPU laptop took 267 s (e5) and 771 s
  (BGE-M3), one run each.
- The 4 chunks longer than 512 tokens (of 465) are cut by e5. None of them is
  a gold or related chunk of the development questions.

## Held-out test (run once)
The 20 held-out questions were committed before any retrieval was run on
them. The pipeline was then frozen (e5-large first stage, reranker on the top
10) and run one time. Nothing was changed afterwards.

| 16 answerable held-out questions | R@1 | R@3 | R@10 | MRR |
|---|---|---|---|---|
| e5 alone | 13 | 14 | 15 | 0.86 |
| e5 + reranker | 14 | 15 | 15 | 0.91 |

- With the reranker, the right article is first for 14 of 16 questions
  (Arabic 8 of 8, French 6 of 8) and in the top 3 for 15 of 16.
- One question (q111) is missed by both: its article was 24th in the e5 list,
  outside the top 10 given to the reranker. The cause was not investigated.
- The reranker changed the rank of only 3 questions (better on 2, worse on
  1). On the 33 development questions its gain was larger (R@1 from 19 to
  25). The gain is not confirmed on the held-out set.
- With 16 questions, one question is about 6 points. Treat the result as a
  rough indication, not as a precise accuracy.
- The held-out score is higher than the development score. We did not check
  why; the new questions may simply be easier. The same person wrote both
  sets.
- The held-out questions are now used. A new experiment needs a new batch of
  unseen questions.

## Refusal: open problem
The top-1 cosine score does not separate answerable from unanswerable
questions for either model (e5: answerable 0.782-0.889, unanswerable
0.771-0.878; BGE-M3: answerable 0.525-0.723, unanswerable 0.479-0.700). With
e5, a threshold set below the lowest answerable score would catch only 2 of
the 7 development questions without an answer. The best reranker score does
not solve it either: on the development set a threshold below the lowest
answerable score (-4.09) would catch 1 of 7, and on the held-out set (best
scores of the 4 unanswerable questions from -5.28 to 0.47, lowest answerable
best score -4.14) it would catch 2 of 4. Several unanswerable questions
retrieve the right article but ask for a figure that a government decree,
absent from the corpus, defines. Refusal will have to come from the answer
generation step, and will be measured there.

## Planned
- Choose a free LLM, test its Arabic quality, and build answers that cite the
  article and refuse when the corpus has no answer.
- Measure citation correctness, refusal accuracy and faithfulness.
- Streamlit app (chat page + evaluation page), deployed on Hugging Face Spaces.
- Any new retrieval experiment will use a new batch of unseen questions.

## Limits
- The texts are laws as originally published, not consolidated, and stop
  around 2019-2020. Many details are left to government decrees that are not
  in the corpus.
- Licence of the source texts is unverified; the texts are not included in
  this repository. See `data/README.md`.
- Only the Arabic text published in the Journal Officiel (JORT) is authentic.
- The setup steps below were written from our own installation history. They
  were not tested on a clean machine.

## Setup (Windows, Python 3.12)
The source texts are not in this repository (see `data/README.md`). The
scripts expect them in a folder `../tn-source` next to this project. Run all
commands from the project folder.

1. `python -m venv .venv`, then activate it.
2. `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`
   (CPU build of PyTorch, installed first).
3. `pip install -r requirements.txt`
4. Get the source texts yourself, after checking their licence:
   `git clone --depth 1 https://github.com/LawCodex/tn.git ../tn-source`
5. `python src/parse_laws.py`, then `python src/build_chunks.py`.
6. `python src/fetch_model.py intfloat/multilingual-e5-large --go`, then
   `python src/encode_dense.py e5`.
7. Experiments: `python src/bm25_baseline.py`, `python src/score_dense.py e5`.
   The reranker needs `python src/fetch_model.py BAAI/bge-reranker-v2-m3 --go`
   before `python src/rerank_eval.py`.  

## Disclaimer
This project is not legal advice.
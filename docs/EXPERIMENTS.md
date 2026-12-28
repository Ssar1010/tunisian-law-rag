# Experiment log

One line per experiment. Raw outputs are in `eval/results/`. The README shows
only the current summary; older versions stay in the Git history.

"Dev" = the 33 answerable development questions. "Held-out" = 16 answerable
questions committed before they were used. R@k = the right article is in the
top k.

| # | Experiment | Result (counts) | Result file | Commit | Decision |
|---|---|---|---|---|---|
| 1 | BM25 baseline, first 17 answerable questions | R@5 8/17; French 0/8 | bm25_baseline_17q.txt | 85a5346 | Sample too small; repeat on more questions |
| 2 | BM25 baseline, 33 dev questions | R@1 7, R@5 11, MRR 0.25; French 0/16; light Arabic normalization gave no gain (R@3 9 to 8) | bm25_baseline_33q.txt | 72923b3 | BM25 alone cannot serve French questions |
| 3 | Token lengths of the 465 chunks | 4 chunks above e5's 512-token limit; longest about 840 tokens | token_lengths.txt | 7b056ac | Keep one chunk per article |
| 4 | e5-large dense search | R@1 19, R@3 28, R@5 31, MRR 0.72 | e5_dense_33q.txt | 7c77379 | Far above BM25 |
| 5 | BGE-M3 dense search | R@1 21, R@3 27, R@5 28, MRR 0.74 | bge_dense_33q.txt | 2f1b2ab | Same level as e5 (better on 7 questions, worse on 9, 17 tie) |
| 6 | Rank fusion (RRF) with BM25, and between the two dense models | BM25 hybrids: MRR 0.64; e5 + BGE-M3: MRR 0.73 | fusion_33q.txt | e0b29b2 | No hybrid; BM25 lowered the results |
| 7 | Reranker on the e5 top 10 (dev) | R@1 19 to 25, MRR 0.72 to 0.85; better on 10, worse on 1 | rerank_e5_top10_33q.txt | fb2cc30 | Provisional pipeline |
| 8 | Held-out test, run once (16 questions) | R@1 13 to 14, R@3 14 to 15, MRR 0.86 to 0.91 | heldout_e5_rerank.txt | 61020d4 | Reranker gain not confirmed (+1 only); this question set is now used |
| 9 | First LLM check: gemini-3.1-flash-lite, 7 development questions (5 with an answer, 2 without), top 3 reranked articles in the prompt | 5 of 5 answered with the right article cited; 2 of 2 refused; 0 invented article ids; 1 to 6 s per answer | llm_dev7_gemini-3.1-flash-lite.txt | same commit | First look only, not a score: the right article was always in the prompt. Free limits seen in AI Studio: 3.1-flash-lite 15 requests per minute and 500 per day; 3.8-flash 5 per minute and 20 per day, 22 to 115 s per call and one 503 error, so 3.1-flash-lite is used |
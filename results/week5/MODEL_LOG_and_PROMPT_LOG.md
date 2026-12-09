# Model log and prompt log - Week 5

**Run:** 2026-12-09T20:48:11+00:00 (Google Colab, GPU: cuda). `stub_models` = **false** (the real models were used).

## Prompt log
**No prompt.** No generative AI is used. No text is generated, so there is no prompt, no temperature and no system message. The system only finds and ranks existing FAQ answers.

## Models and methods
| Method | What it is | Settings |
|---|---|---|
| Reference: keyword (no AI) | counts shared words | answers only if at least 3 words are shared |
| V1: TF-IDF | scikit-learn TfidfVectorizer + cosine similarity | lowercase, English stop words |
| BM25 (component) | rank_bm25 BM25Okapi | k1 = 1.5, b = 0.75 |
| V2: embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) + cosine similarity | pretrained, not fine-tuned |
| V3: hybrid | BM25 + V2 combined by reciprocal rank fusion (k = 60), top 10 candidates, then `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranks the top 5 | input = question + FAQ question + FAQ answer; score = sigmoid of the cross-encoder output |

## Decision rule (the same for every method)
Answer only if the best score is at or above a threshold. Thresholds were chosen on the **tuning half** only (highest accuracy with false acceptance at most 10%; ties go to the smallest threshold) and locked before the final half was scored. Locked thresholds: keyword 3, TF-IDF 0.68, BM25 6.5, V2 0.59, V3 0.805.

## Environment
Python 3.13.18; scikit-learn 1.6.1; rank-bm25 0.2.2; sentence-transformers 5.7.0; torch 2.14.1+cu130; transformers 5.24.1; numpy 2.4.6.

## Data used
FAQ: 134 entries (plain condition) or 213 documents (alias condition). Questions: 302 (152 tuning, 150 final). Random seed: none needed, all methods are deterministic (the split used seed 42).

## Speed (median per question, GPU)
- keyword_baseline: 0.101 ms (95th percentile 0.194 ms)
- tfidf: 1.096 ms (95th percentile 1.413 ms)
- bm25: 0.261 ms (95th percentile 0.464 ms)
- semantic: 7.628 ms (95th percentile 11.991 ms)
- hybrid_rerank: 19.555 ms (95th percentile 28.693 ms)

Model load time (seconds): keyword_baseline 0.0, tfidf 1.87, bm25 0.0, semantic 30.41, hybrid_rerank 5.38.

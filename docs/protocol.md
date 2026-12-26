# Protocol for the confirmatory study

Written and committed before any result on the held-out corpora was computed.

**Development corpora** (already seen): SciFact, NFCorpus, ArguAna, FiQA. The method was designed on these.
**Held-out corpora** (not looked at): SciDocs and four CQADupStack forums (Android, Physics, Programmers, Mathematica). Revisions are pinned in `experiments/download.py`.

**Retrievers:** BM25, TF-IDF cosine, and all-MiniLM-L6-v2 dense cosine (first 128 tokens). Dense retrieval may skip FiQA for time.
**Scores:** top-1; IDF-normalised top-1 (lexical retrievers); mean of the top 5. All three fall or stay equal when documents are deleted.
**Method:** partial-deletion calibration with judging depth J = 0, 1, 3, 5.
**Comparisons:** all calibration queries fully judged (reference); the same number of fully judged queries; a threshold moved unchanged from each development corpus; the earlier document pseudo-query heuristic (lexical retrievers).
**Splits:** 200 random halves (calibration / test). J = 0 uses the whole unlabelled calibration half. J >= 1 uses 50 calibration queries, and 20 as a secondary setting. alpha = 0.05, 0.10 (primary), 0.20.

**What the splits can and cannot show.** Random halves are exchangeable, so the theorem makes the mean false-answer rate at most alpha here. Checking that is a test of the code. The open question is how much coverage the bound gives up.

**Primary questions, at alpha = 0.10 on the held-out corpora**
1. Is the mean false-answer rate at most 0.10 for J = 0 and J = 1 in every corpus, retriever and score?
2. What share of the coverage of 50 fully judged queries does J = 1 with 50 queries keep? We call the bound tight if the median share is at least 0.80.
3. How many judgements per query does exact top-1 calibration need when judging stops at the first irrelevant result?

**Secondary, outside the guarantee:** the false-answer rate on real questions from the other three forums, which the corpus was not built to answer.

No setting may change after held-out results are seen. Anything added later is labelled exploratory.

---

# Changes after the held-out results (25 December 2026)

1. **ArguAna correction.** ArguAna queries are corpus documents, and copies must be excluded from their own rankings. For 107 of the 1,401 queries the copy has another identifier and had been missed. Copies are now matched by text. This changes the development results and the thresholds moved from ArguAna, not the proposed rule on held-out corpora. Everything was rerun. Moved thresholds above the target went from 78 to 82 of 120 (BM25 and TF-IDF).
2. **Lazy judging** (`lazy_threshold`) was added after an independent review pointed out that only an upper order statistic is needed. It returns the fully judged threshold, whose rate and coverage were already planned results. Only its number of judgements is new.
3. **Exact expected rates**, the comparison with a gate that answers at random, and the share of all queries answered were added (`experiments/added.py`).
4. The dense retriever had not been evaluated when items 1 to 3 were decided.

## Dense retriever (26 December 2026)

Finished last, on four forums, SciDocs, SciFact, NFCorpus and ArguAna. FiQA was skipped to save time, as the protocol allows. The lexical results
were known by then; the method, scores, depths and analysis were not changed. Lazy judging and the exact rates (added after the lexical results) were
applied in the same way. The label-free pseudo-query heuristic was run only with the lexical retrievers.

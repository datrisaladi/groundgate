# groundgate

A small Python library, CLI and FastAPI demo that decides whether a retrieval system found enough support to answer a question, or should abstain. It comes with a reproducible study of what happens when the abstention threshold is moved to a new corpus.

**Question.** A threshold is calibrated so that P(answer | unsupported) <= alpha. Does that still hold on another corpus, and can it be repaired without labelled target queries?

**Short answer.**
- Moving a threshold unchanged is unreliable. At alpha = 0.10 with BM25, the mean false-answer rate over 12 source-target pairs was 0.17 to 0.40 depending on the score, and the worst pair reached 1.00.
- Our label-free method, deletion self-calibration, helps for some scores and not others. With the normalised top-1 score it averaged 0.066 (worst pair 0.093). With the raw top-1 score it averaged 0.246 and failed.
- A few known-unsupported target queries work better. Ten were enough to keep the mean rate below alpha for every score, at somewhat lower coverage than full in-domain calibration (0.16 against 0.21 for the normalised score). At alpha = 0.05, ten examples are too few and the gate always abstains.
- These lexical scores separate supported from unsupported queries only weakly (AUROC 0.51 to 0.75 by target corpus, averaged over sources). Even in-domain, the gate answers only about 15 to 24% of supported queries at alpha = 0.10. This is a study tool, not a production safety control.

## How it works

```mermaid
flowchart LR
    Q[Query] --> R[BM25 or TF-IDF index]
    D[Corpus] --> R
    R --> S[Support score]
    S --> G{score > threshold?}
    G -- yes --> A[Answer with top-k documents]
    G -- no --> N[Abstain]
    D --> P[Sample documents and make pseudo-queries]
    P --> X[Search with the source document deleted]
    X --> C[Conformal order statistic]
    C --> G
```

Deletion self-calibration samples target documents, turns each into a pseudo-query, removes that document from the ranking, and treats the remaining scores as pseudo-unsupported calibration examples. **It has no formal guarantee**: pseudo-queries are not exchangeable with real queries.

## Results

BM25, alpha = 0.10, mean over the 12 cross-corpus pairs and 30 random splits. FAR is the realised false-answer rate. Coverage is the answer rate on queries with a relevant document in the top 10. "Above" counts pairs whose 95% bootstrap interval lies entirely above alpha.

| Score | Method | Mean FAR | Worst pair | Above | Coverage |
|---|---|---:|---:|---:|---:|
| top1 | In-domain (reference) | 0.096 | 0.098 | 0/12 | 0.204 |
| top1 | Source threshold, unchanged | 0.395 | 1.000 | 6/12 | 0.449 |
| top1 | Weighted conformal | 0.023 | 0.095 | 0/12 | 0.046 |
| top1 | 10 target labels | 0.087 | 0.100 | 0/12 | 0.183 |
| top1 | 50 target labels | 0.092 | 0.101 | 0/12 | 0.196 |
| top1 | Deletion self-calibration (sentence) | 0.246 | 0.463 | 9/12 | 0.418 |
| margin | In-domain (reference) | 0.093 | 0.096 | 0/12 | 0.235 |
| margin | Source threshold, unchanged | 0.232 | 0.755 | 5/12 | 0.330 |
| margin | Weighted conformal | 0.026 | 0.114 | 0/12 | 0.070 |
| margin | 10 target labels | 0.084 | 0.095 | 0/12 | 0.190 |
| margin | 50 target labels | 0.091 | 0.101 | 0/12 | 0.223 |
| margin | Deletion self-calibration (sentence) | 0.163 | 0.196 | 9/12 | 0.329 |
| norm_top1 | In-domain (reference) | 0.096 | 0.104 | 0/12 | 0.208 |
| norm_top1 | Source threshold, unchanged | 0.173 | 0.467 | 6/12 | 0.288 |
| norm_top1 | Weighted conformal | 0.021 | 0.050 | 0/12 | 0.045 |
| norm_top1 | 10 target labels | 0.079 | 0.092 | 0/12 | 0.165 |
| norm_top1 | 50 target labels | 0.098 | 0.116 | 0/12 | 0.209 |
| norm_top1 | Deletion self-calibration (sentence) | 0.066 | 0.093 | 0/12 | 0.147 |
| logistic | In-domain (reference) | 0.093 | 0.103 | 0/12 | 0.200 |
| logistic | Source threshold, unchanged | 0.170 | 0.486 | 6/12 | 0.287 |
| logistic | Weighted conformal | 0.022 | 0.089 | 0/12 | 0.058 |
| logistic | 10 target labels | 0.080 | 0.110 | 0/12 | 0.162 |
| logistic | 50 target labels | 0.092 | 0.105 | 0/12 | 0.197 |
| logistic | Deletion self-calibration (sentence) | 0.105 | 0.178 | 4/12 | 0.228 |

![False-answer rate after moving a threshold](results/figures/fig1_transfer_heatmap.png)
![Methods by target corpus](results/figures/fig2_methods_by_target.png)

What else the runs show:

- **Weighted conformal** kept the rate low mainly by abstaining: coverage was 0.045 to 0.070. A likely reason is poor overlap between the corpora, which pushes thresholds up, but we did not measure this directly.
- **The pseudo-query type matters a lot.** With BM25 and the normalised score, mean FAR was 0.066 for sentence windows, 0.111 for titles and 0.481 for keyword sets.
- **It depends on the retriever too.** With TF-IDF and the normalised score, self-calibration was very conservative (FAR 0.022, coverage 0.063).

All alphas (0.05, 0.1, 0.2), both retrievers, standard deviations and intervals are in [`results/`](results): `summary.csv`, `pairs.csv`, `auroc.csv` and `results.json`.

## Quickstart

```bash
pip install -e ".[api,experiments,dev]"
pytest -q
groundgate docs.txt "does aspirin lower fever?" --alpha 0.1   # one document per line
uvicorn groundgate.api:app                                     # then open /docs
python experiments/run.py                                      # downloads data, about 5 minutes
```

```python
from groundgate import GroundGate

gate = GroundGate(docs)
gate.calibrate(queries_known_to_be_unsupported, alpha=0.1)  # preferred
gate.self_calibrate(alpha=0.1)                              # label-free, no guarantee
print(gate.decide("does aspirin lower fever?"))
```

An uncalibrated gate always abstains, as does one with too few calibration examples for the requested alpha.

## Setup

- **Data:** BEIR test queries for SciFact (300), NFCorpus (323), ArguAna (1,401) and FiQA (648). In ArguAna the query's own document is excluded.
- **Unsupported example:** the query with all its judged-relevant documents removed from the ranking. If nothing relevant was in the top 10 to begin with, both variants have the same top 10, so each query contributes one unsupported example.
- **Splits:** by query, one third each for training, calibration and test, repeated 30 times with fixed seeds.
- **Threshold:** the ceil((1 - alpha)(n + 1))-th smallest unsupported score.
- **Logistic score:** fitted on source training queries only. For the in-domain row, only its threshold comes from the target.
- **Primary pseudo-query:** sentence windows, chosen before any results were seen. The other two types are an ablation.

## Limitations

- The unsupported queries are made by deleting documents. Questions users ask that a corpus cannot answer may look different.
- BEIR relevance judgements are incomplete, so some "unsupported" queries may still have an unjudged relevant document in the ranking.
- For every score except logistic, the in-domain, target-label and self-calibration rows ignore the source corpus, so their 12 pairs are really 4 distinct target results. Four corpora are not enough to claim generality.
- Pseudo-query lengths are drawn from the lengths of all target queries, including test queries. No labels or text are used, but it is transductive.
- The target-label rows are favoured by the setup: calibration and test queries come from the same query set, so the mean rate is expected to meet alpha. With ten labels a single split varies a lot (standard deviation 0.048 to 0.125 with BM25).
- The weights for weighted conformal are fitted on unmodified rankings and applied to deleted ones, so its theoretical guarantee does not apply here.
- Bootstrap intervals resample test queries only. They leave out calibration variability and are not corrected for multiple comparisons.
- "Supported" means a relevant document was retrieved. It does not mean a generated answer would be correct. No language model was used.
- The library gate offers BM25 with the normalised score only; the other scores live in the experiment code. Its self-calibration defaults to 10-word pseudo-queries, so set `query_words` to match your users' queries.

## References

- N. Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS Datasets and Benchmarks, 2021.
- R. J. Tibshirani, R. Foygel Barber, E. Candes, A. Ramdas, "Conformal Prediction Under Covariate Shift", NeurIPS, 2019.

MIT License. Author: Datri Saranya Saladi.

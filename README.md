# groundgate

A small Python library, CLI and FastAPI demo that decides whether a retrieval system found enough support to answer a question, or should abstain. It includes a method for setting the abstention threshold on a **new corpus with few or no labels**, and the experiments that test it.

**Problem.** A gate answers when the retrieval score is above a threshold. A threshold tuned on one corpus is unreliable on another: aiming for a false-answer rate of 0.10, we measured rates from 0 to 1.000 on five unseen corpora.

**Idea.** Deleting documents from a ranking can never raise its top score. So the score of an ordinary query, support included, is an upper bound on the score it would have if the corpus lost its answer. Calibrating on that bound is safe. If someone marks a top result as relevant, delete it and the bound gets tighter.

**What we found**
- With **no labels**, the false-answer target holds, but the gate answers at most a share alpha of all queries.
- **Lazy judging** asks about a result only if it can still change the threshold. For 50 queries and top-1 scores it needed about **8 yes/no judgements in total** and gives *exactly* the threshold of full labelling.
- The guarantee survives relevant documents that the judge overlooks. It does not survive irrelevant documents marked as relevant.
- **The scores are weak.** Even with full labels the gate covers only 8 to 31% of supported queries at a target of 0.10. Calibration makes a score safe, not informative. This is a research tool, not a production safety control.

## How it works

```mermaid
flowchart LR
    Q[Ordinary user queries] --> R[Search the new corpus]
    R --> B[Top score = upper bound]
    B --> L{Can this query still<br/>change the threshold?}
    L -- yes --> J[Ask: is this result relevant?]
    J -- relevant --> X[Delete it, bound drops]
    X --> L
    J -- not relevant --> E[Bound is exact]
    E --> L
    L -- no --> T[Conformal threshold]
    T --> G[Answer if score > threshold, else abstain]
```

The guarantee: for queries like the calibration ones, the chance of answering after all their supporting documents are removed is at most alpha, on average over calibration samples. It needs a fixed scoring function (exact search, frozen corpus statistics). It does not cover rerankers, and it is not a bound on wrong answers among answered questions.

## Results on five unseen corpora

SciDocs and four CQADupStack forums, top-1 score, target 0.10, mean over 200 random splits. Coverage is the answer rate on queries with a relevant document in the top 10. A gate that answers at random has a rate and a coverage of 0.10.

| Retriever | Threshold | Mean false-answer rate | Range over corpora | Coverage | Judgements |
|---|---|---:|---:|---:|---:|
| BM25 | Moved from another corpus | 0.205 | 0.000 to 0.913 | 0.296 | full labels elsewhere |
| BM25 | Document pseudo-queries (heuristic) | 0.275 | 0.113 to 0.397 | 0.488 | 0 |
| BM25 | **Ours**, no labels | 0.052 | 0.033 to 0.077 | 0.179 | 0 |
| BM25 | **Ours**, first result of 50 queries | 0.095 | 0.090 to 0.098 | 0.254 | 50 |
| BM25 | **Ours**, lazy judging of 50 queries | 0.098 | 0.094 to 0.105 | 0.259 | 9 |
| BM25 | **Ours**, lazy judging of all queries | 0.099 | 0.096 to 0.102 | 0.268 | 84 |
| TF-IDF | Moved from another corpus | 0.476 | 0.029 to 0.896 | 0.628 | full labels elsewhere |
| TF-IDF | Document pseudo-queries (heuristic) | 0.205 | 0.130 to 0.243 | 0.386 | 0 |
| TF-IDF | **Ours**, no labels | 0.064 | 0.041 to 0.083 | 0.161 | 0 |
| TF-IDF | **Ours**, first result of 50 queries | 0.096 | 0.091 to 0.100 | 0.220 | 50 |
| TF-IDF | **Ours**, lazy judging of 50 queries | 0.098 | 0.091 to 0.101 | 0.224 | 8 |
| TF-IDF | **Ours**, lazy judging of all queries | 0.100 | 0.099 to 0.101 | 0.231 | 70 |
| MiniLM | Moved from another corpus | 0.220 | 0.001 to 0.613 | 0.376 | full labels elsewhere |
| MiniLM | **Ours**, no labels | 0.040 | 0.019 to 0.070 | 0.140 | 0 |
| MiniLM | **Ours**, first result of 50 queries | 0.095 | 0.092 to 0.099 | 0.249 | 50 |
| MiniLM | **Ours**, lazy judging of 50 queries | 0.101 | 0.100 to 0.102 | 0.258 | 11 |
| MiniLM | **Ours**, lazy judging of all queries | 0.099 | 0.098 to 0.100 | 0.262 | 97 |

![Held-out results](results/figures/fig5_partial_deletion.png)

The corpora, scores and questions were fixed in [`docs/protocol.md`](docs/protocol.md) before these results were computed. Lazy judging and a data correction came later and are listed there. Other scores and targets are in [`results/confirm.csv`](results/confirm.csv) and [`results/added.csv`](results/added.csv).

## Development study

Four BEIR corpora, BM25, target 0.10, mean over 12 source-target pairs and 30 splits. "Worst pair" is the highest rate.

| Score | Method | Mean FAR | Worst pair | Coverage |
|---|---|---:|---:|---:|
| top1 | In-domain (reference) | 0.098 | 0.099 | 0.210 |
| top1 | Source threshold, unchanged | 0.395 | 1.000 | 0.449 |
| top1 | Weighted conformal | 0.023 | 0.095 | 0.046 |
| top1 | 10 judged queries | 0.086 | 0.100 | 0.184 |
| top1 | 50 judged queries | 0.091 | 0.098 | 0.198 |
| top1 | Pseudo-queries (sentence) | 0.238 | 0.429 | 0.411 |
| margin | In-domain (reference) | 0.095 | 0.101 | 0.240 |
| margin | Source threshold, unchanged | 0.226 | 0.735 | 0.322 |
| margin | Weighted conformal | 0.026 | 0.114 | 0.070 |
| margin | 10 judged queries | 0.085 | 0.095 | 0.195 |
| margin | 50 judged queries | 0.088 | 0.092 | 0.224 |
| margin | Pseudo-queries (sentence) | 0.148 | 0.188 | 0.314 |
| norm_top1 | In-domain (reference) | 0.098 | 0.104 | 0.215 |
| norm_top1 | Source threshold, unchanged | 0.229 | 0.731 | 0.345 |
| norm_top1 | Weighted conformal | 0.021 | 0.050 | 0.045 |
| norm_top1 | 10 judged queries | 0.079 | 0.092 | 0.169 |
| norm_top1 | 50 judged queries | 0.101 | 0.116 | 0.218 |
| norm_top1 | Pseudo-queries (sentence) | 0.049 | 0.087 | 0.133 |
| logistic | In-domain (reference) | 0.093 | 0.104 | 0.207 |
| logistic | Source threshold, unchanged | 0.189 | 0.486 | 0.324 |
| logistic | Weighted conformal | 0.022 | 0.089 | 0.058 |
| logistic | 10 judged queries | 0.078 | 0.110 | 0.165 |
| logistic | 50 judged queries | 0.091 | 0.101 | 0.202 |
| logistic | Pseudo-queries (sentence) | 0.086 | 0.170 | 0.209 |

![False-answer rate after moving a threshold](results/figures/fig1_transfer_heatmap.png)

Weighted conformal calibration stayed safe mainly by abstaining. The pseudo-query heuristic, our first attempt, works for some scores and fails for others, and has no guarantee.

## Quickstart

Use `gate.decide_many(["first question", "second question"], k=5)` to reuse a calibrated
index and score queries in order. For the demo service, POST to `/decide/batch` with
`queries` (1 to 128 strings) instead of `query`. The demo self-calibrates once per
request using a heuristic without a coverage guarantee. For judged calibration use
either a total `budget` or per-query `depth`. Read `gate.judgements` for the actual cost.

```bash
pip install -e ".[api,experiments,dev]"
pytest -q
groundgate docs.txt "does aspirin lower fever?" --alpha 0.1   # one document per line
uvicorn groundgate.api:app                                     # then open /docs
```

```python
from groundgate import GroundGate

gate = GroundGate(docs)
gate.calibrate_from_queries(user_queries, alpha=0.1)                     # no labels
gate.calibrate_from_queries(user_queries, alpha=0.1, judge=is_relevant)  # asks only where it matters
print(gate.judgements, gate.decide("does aspirin lower fever?"))
```

`is_relevant(query, doc_index)` returns True or False. If unsure, return False. An uncalibrated gate always abstains, as does one with too few queries (at least 9 are needed for alpha = 0.1).

Reproduce the experiments:

```bash
python experiments/run.py                        # development study
python experiments/confirm.py features lexical   # downloads the corpora
python experiments/confirm.py features dense     # slow on a CPU; saves progress
python experiments/confirm.py evaluate
python experiments/added.py                      # lazy judging, exact rates, random gate
```

## Limitations

- Unsupported queries are made by deleting documents. If a share u of real queries has no answer in the corpus, the guarantee for them is only alpha / u.
- The guarantee is an average. With 50 queries, about 13% of single calibrations gave a rate above 0.15; with a whole half of the queries, about 1%.
- Benchmark labels played the judge. No human or automatic judge was tested.
- Four of the five unseen corpora are forums from one collection, and all are in English.
- In the development table, only the unchanged, weighted and logistic results depend on the source corpus. The others rest on four distinct corpora.
- "Supported" means that a relevant document was retrieved, not that a generated answer would be correct. No language model was used.
- The library gate uses BM25 with the normalised top-1 score. The other scores and retrievers are in the experiment code.

## References

- N. Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS Datasets and Benchmarks, 2021.
- D. Hoogeveen, K. Verspoor, T. Baldwin, "CQADupStack: A Benchmark Data Set for Community Question-Answering Research", ADCS, 2015.
- R. J. Tibshirani, R. Foygel Barber, E. Candes, A. Ramdas, "Conformal Prediction Under Covariate Shift", NeurIPS, 2019.
- Z. Yu, Y. Gu, V. Partovi Nia, M. Asgharian, "Conformal Prediction under Partial Verification", arXiv:2610.10829, 2026. Lazy judging applies their principle of verifying only what can change the threshold.

MIT License. Author: Datri Saranya Saladi.

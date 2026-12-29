<div align="center">

# groundgate

**A Python library that decides whether a search over your documents found enough support to answer a question, or should abstain**

[![Follow @datrisaladi](https://img.shields.io/badge/Follow-@datrisaladi-181717?style=for-the-badge&logo=github)](https://github.com/datrisaladi)
[![Star this repo](https://img.shields.io/badge/Star-this%20repo-e3b341?style=for-the-badge&logo=github)](https://github.com/datrisaladi/groundgate)

[![tests](https://github.com/datrisaladi/groundgate/actions/workflows/tests.yml/badge.svg)](https://github.com/datrisaladi/groundgate/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Results](#results) •
[How it works](#how-it-works) •
[Quick start](#quick-start) •
[Usage](#usage) •
[Limitations](#limitations)

<img src="results/figures/fig5_partial_deletion.png" width="85%" alt="Left: false-answer rates on five unseen corpora against the target of 0.10. Right: coverage against the number of relevance judgements used">

</div>

## Overview

A gate answers when the retrieval score is above a threshold. A threshold tuned on one document collection is unreliable on another: aiming for a false-answer rate of 0.10, we measured rates from 0 to 1.000 on five unseen corpora. groundgate sets the threshold on a **new corpus with few or no labels**. The repo has the library, a CLI, a FastAPI demo and the experiments that test the method.

> **Bottom line:** with 50 ordinary queries and 8 to 11 yes/no judgements on average, the mean false-answer rate on the unseen corpora is 0.098 to 0.101 at a target of 0.10 (top-1 score). The scores are weak, though: across all scores tested, even with 50 fully judged queries, the gate covers only 8 to 31% of supported queries. This is a research tool and should not be used as a production safety control.

## Results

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

Rates slightly above 0.10 come from averaging over only 200 splits. The exact expected rates are at most 0.100 and are in the `far_exact` column of [`results/added.csv`](results/added.csv).

The corpora, scores and questions were fixed in [`docs/protocol.md`](docs/protocol.md) before these results were computed. Lazy judging and a data correction came later and are listed there. Other scores and targets are in [`results/confirm.csv`](results/confirm.csv) and [`results/added.csv`](results/added.csv).

### What we found

- With **no labels**, the false-answer target holds, but the gate answers at most a share alpha of all queries.
- **Lazy judging** asks about a result only if it can still change the threshold. It gives *exactly* the threshold of full labelling. For 50 queries and top-1 scores it needed 8 to 11 judgements in total on average, depending on the retriever.
- The guarantee survives relevant documents that the judge overlooks. It does not survive irrelevant documents marked as relevant.
- Calibration controls how often the gate answers wrongly. It does not make a weak score better at telling supported from unsupported queries.

### Development study

Four BEIR corpora, BM25, target 0.10, mean over 12 source-target pairs and 30 splits. FAR is the false-answer rate, and "Worst pair" is the highest one.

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

## How it works

```mermaid
flowchart LR
    Q["Ordinary user queries"] --> R["Search the new corpus"]
    R --> B["Top score = upper bound"]
    B --> L{"Can this query still<br/>change the threshold?"}
    L -- yes --> J["Ask: is this result relevant?"]
    J -- relevant --> X["Delete it, bound drops"]
    X --> L
    J -- not relevant --> E["Bound is exact"]
    E --> L
    L -- no --> T["Conformal threshold"]
    T --> G["Answer if score > threshold,<br/>else abstain"]
```

1. **Bound:** deleting documents from a ranking can never raise its top score. So the score of an ordinary query, support included, is an upper bound on the score it would have if the corpus lost its answer. Calibrating on that bound is safe.
2. **Tighten:** if someone marks a top result as relevant, delete it and the bound gets tighter. Only queries that can still change the threshold are asked about.
3. **Calibrate:** the threshold is a conformal quantile of the bounds, chosen for the target rate alpha.
4. **Decide:** a new query is answered if its score is above the threshold.

### What the guarantee covers

For queries like the calibration ones, the chance of answering after all their supporting documents are removed is at most alpha, on average over calibration samples. It needs a fixed scoring function (exact search, frozen corpus statistics). It does not cover rerankers, and it is not a bound on wrong answers among answered questions.

## Quick start

**You need:** Python 3.10 or newer. `pip` installs numpy, scipy and scikit-learn. No dataset or model is needed for the library.

Windows (PowerShell):

```powershell
git clone https://github.com/datrisaladi/groundgate.git
cd groundgate
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

macOS/Linux:

```bash
git clone https://github.com/datrisaladi/groundgate.git
cd groundgate
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Save this as `demo.py` and run `python demo.py`:

```python
from groundgate import GroundGate

docs = [
    "Aspirin lowers fever and eases mild pain.",
    "Insulin controls blood sugar in people with diabetes.",
    "Penicillin treats many bacterial infections.",
    "Statins reduce cholesterol in the blood.",
    "Quinine was an early treatment for malaria.",
    "Vitamin C prevents scurvy.",
    "Iron tablets help with anaemia.",
    "Antacids relieve heartburn.",
    "Zinc shortens diarrhoea in children.",
    "Codeine can calm a dry cough.",
]
# One ordinary user question per document, in the same order.
questions = [
    "what lowers a fever", "drug to control blood sugar", "treatment for bacterial infections",
    "how to reduce cholesterol", "early malaria treatment", "what prevents scurvy",
    "tablets for anaemia", "how to relieve heartburn", "zinc for children with diarrhoea",
    "medicine for a dry cough",
]


def is_relevant(question, doc_index):  # in practice a person answers this
    return questions.index(question) == doc_index


gate = GroundGate(docs)
gate.calibrate_from_queries(questions, alpha=0.1, judge=is_relevant)
print("judgements used:", gate.judgements)
for q in ("does aspirin lower fever?", "who won the football match?"):
    d = gate.decide(q, k=1)
    print("ANSWER " if d.answer else "ABSTAIN", f"{d.score:.3f} against {d.threshold:.3f}", q)
```

You should see:

```text
judgements used: 11
ANSWER  0.425 against 0.340 does aspirin lower fever?
ABSTAIN 0.000 against 0.340 who won the football match?
```

Every question here has a relevant top result, so all ten had to be checked. The savings from lazy judging appear when many queries have no relevant top result, as in the results above.

## Usage

### Calibrate and decide

```python
gate = GroundGate(docs)
gate.calibrate_from_queries(user_queries, alpha=0.1)                     # no labels
gate.calibrate_from_queries(user_queries, alpha=0.1, judge=is_relevant)  # asks only where it matters
print(gate.judgements, gate.decide("does aspirin lower fever?"))
gate.decide_many(["first question", "second question"], k=5)             # same order as the input
```

`is_relevant(query, doc_index)` returns True or False. If unsure, return False. An uncalibrated gate always abstains, as does one with too few queries (at least 9 are needed for alpha = 0.1).

| Method | Labels | Guarantee |
|---|---|---|
| `calibrate_from_queries(queries)` | none | yes, but at most a share alpha of queries is answered |
| `calibrate_from_queries(queries, judge=...)` | yes/no judgements | yes, if nothing irrelevant is marked relevant |
| `calibrate(unsupported_queries)` | queries known to have no support | yes, for future queries like them |
| `self_calibrate()` | none | no, it is the pseudo-query heuristic |

To limit the work of a judge, use either a total `budget` or a per-query `depth`. Read `gate.judgements` for the actual cost.

### Command line

```bash
groundgate docs.txt "does aspirin lower fever?" --alpha 0.1
```

`docs.txt` is your own UTF-8 file with one document per line. The command prints ANSWER or ABSTAIN with the score, the threshold and the top documents. It uses `self_calibrate`, so it has no guarantee.

### Demo service

```bash
pip install -e ".[api]"
uvicorn groundgate.api:app
```

Then open <http://127.0.0.1:8000/docs>.

| Endpoint | Body |
|---|---|
| `POST /decide` | `docs` (3 to 5000 strings), `query`, and optionally `alpha` and `k` |
| `POST /decide/batch` | the same with `queries` (1 to 128 strings) instead of `query`, and optionally `unsupported_queries` |
| `GET /health` | none |

The service self-calibrates once per request with the heuristic that has no coverage guarantee. If you send `unsupported_queries`, it calibrates on those instead.

### Reproduce the experiments

```bash
pip install -e ".[experiments]"
python experiments/run.py                        # development study
python experiments/confirm.py features lexical   # downloads the corpora
python experiments/confirm.py features dense     # slow on a CPU; saves progress
python experiments/confirm.py evaluate
python experiments/added.py                      # lazy judging, exact rates, random gate
python experiments/confirm_tables.py             # figure at the top, LaTeX tables in paper/
```

The dense step also needs `sentence-transformers`, and it reads the model from the local Hugging Face cache only. Download the model once before you run it:

```bash
pip install sentence-transformers
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
```

### Tests

```bash
pip install -e ".[dev]"
pytest -q
```

## Project structure

```text
groundgate/
├── src/groundgate/
│   ├── gate.py             GroundGate: calibrate and decide
│   ├── prefix.py           partial-deletion bounds and lazy judging
│   ├── conformal.py        plain and weighted conformal thresholds
│   ├── retrieval.py        BM25 and TF-IDF search
│   ├── pseudo.py           pseudo-queries for the heuristic
│   ├── scores.py           scores used in the development study
│   ├── api.py              FastAPI demo
│   └── cli.py              command line
├── experiments/
│   ├── run.py              development study
│   ├── confirm.py          study on the five unseen corpora
│   ├── added.py            lazy judging and exact rates
│   ├── download.py         corpus downloads
│   └── ...                 figures and tables
├── results/                CSV and JSON results, and figures/
├── docs/protocol.md        design fixed before the unseen corpora were scored, and later changes
└── tests/                  pytest suite
```

Corpora and cached features go to `data/`, which git ignores.

## Limitations

- Unsupported queries are made by deleting documents. If a share u of real queries has no answer in the corpus, the guarantee for them is only alpha / u.
- The guarantee is an average. With 50 queries, about 13% of single calibrations gave a rate above 0.15; with a whole half of the queries, about 1%.
- Benchmark labels played the judge. No human or automatic judge was tested.
- Four of the five unseen corpora are forums from one collection, and all are in English.
- In the development table, only the unchanged, weighted and logistic results depend on the source corpus. The others rest on four distinct corpora.
- "Supported" means that a relevant document was retrieved, not that a generated answer would be correct. No language model was used.
- The library gate uses BM25 with the normalised top-1 score. The other scores and retrievers are in the experiment code. The results table above is for the plain top-1 score.

## Troubleshooting

| What you see | Reason and fix |
|---|---|
| The gate always abstains and the threshold is `inf` | It is not calibrated, or there are too few calibration queries. Use at least 9 for alpha = 0.1. The command line needs at least 9 documents for the same reason |
| `need at least 3 documents` | Pass three or more documents |
| `choose depth or budget, not both` | Give `calibrate_from_queries` only one of the two limits |

## Author

**Datri Saranya Saladi** ([@datrisaladi](https://github.com/datrisaladi)), [datri.dev](https://datri.dev)

## Acknowledgements

- N. Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS Datasets and Benchmarks, 2021. Source of the SciFact, NFCorpus, ArguAna, FiQA and SciDocs corpora.
- D. Hoogeveen, K. Verspoor, T. Baldwin, "CQADupStack: A Benchmark Data Set for Community Question-Answering Research", ADCS, 2015.
- R. J. Tibshirani, R. Foygel Barber, E. Candes, A. Ramdas, "Conformal Prediction Under Covariate Shift", NeurIPS, 2019.
- Z. Yu, Y. Gu, V. Partovi Nia, M. Asgharian, "Conformal Prediction under Partial Verification", [arXiv:2610.10829](https://arxiv.org/abs/2610.10829), 2026. Lazy judging applies their principle of verifying only what can change the threshold.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for dense retrieval, and [scikit-learn](https://scikit-learn.org) for the text index.

## License

[MIT](LICENSE)

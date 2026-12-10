# FreezeDesk

**Money-mule detection for Indian banks, trained and tested on real bank data.**

Fraudsters move stolen money through *mule accounts*: accounts that are rented, sold, or opened by people who were tricked. Banks then freeze accounts too broadly, which hurts innocent customers, or too slowly, after the money has already left.

FreezeDesk is a fraud-operations workbench built around that problem. This repository contains its core: the **Involvement Score**. The score rates every account from 0 to 1 for how likely it is to be a mule, and lists the signals behind that score so a human officer can decide what to do.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Models](https://img.shields.io/badge/models-XGBoost%20%7C%20LightGBM-orange) ![Data](https://img.shields.io/badge/data-RBIH%20NFPC%20(real%20bank%20data)-green)

---

## Results

Tested on **19,219 accounts the model never saw**, from the RBIH NFPC dataset (real Indian bank data: 160,153 accounts, about 400 million transactions).

![Results: v1 vs v3](docs/img/results.png)

| Random split (test set) | v1 first run | **v3 current** |
|---|---|---|
| Precision: flagged accounts that are real mules | 71.9% | **77.3%** |
| Innocent accounts wrongly flagged | 159 | **105 (−34%)** |
| False alarm rate | 0.85% | **0.56%** |
| PR-AUC | 0.691 | **0.703** |
| ROC-AUC | 0.943 | 0.938 |
| Precision in the top 1% of scores | 77% | **85%** |

**Time split.** Here the model trains on older accounts and is tested on the newest 20%, which is how a bank would use it. PR-AUC is **0.663** and it catches **60% of new mules**, with 77% of its flags correct.

**Published benchmark** on the same data ([arXiv 2610.21314](https://arxiv.org/abs/2610.21314)): LightGBM scored ROC-AUC 0.948 and PR-AUC 0.733. FreezeDesk lands close to that under a *stricter* setup, because every account is judged only on data from before its cutoff date (see [Honesty checks](#honesty-checks)).

**Fairness.** False-alarm rates for women and men were close in the first run's time split: 0.70% vs 0.61%.

Full outputs: [`docs/results/`](docs/results)

---

## How it works

```mermaid
flowchart LR
    A[Raw data<br/>13 tables, ~400M rows] --> B[Split and slim<br/>chunks to 32 account buckets]
    B --> C[Account signals<br/>per bucket, DuckDB]
    C --> D[Graph signals<br/>shared counterparties and IPs]
    D --> E[Join profile tables<br/>KYC, products, scheme]
    E --> F[(features.parquet<br/>1 row per account)]
    F --> G[Train<br/>XGBoost + LightGBM]
    G --> H[Ensemble score 0-1]
    H --> I[Report<br/>metrics, SHAP reasons, fairness]
```

1. **Preprocessing at scale.** DuckDB streams the transactions in chunks and splits them into 32 account buckets. Each bucket is processed on its own, so the full dataset runs on an **8 GB laptop** (about 4 minutes for the base features).
2. **112 signals per account**, grouped into:
   - *People*: counterparties, senders, top sender share.
   - *Money flow*: same-day pass-through, out/in ratio.
   - *Amount style*: round amounts, amounts just under the ₹50k reporting line.
   - *Timing*: night activity, bursts, the first and last 30 days.
   - *Channels*: UPI, IMPS, cheque and so on.
   - *Graph*: hub counterparties, IPs shared across accounts.
   - *Cash and balance*: cash-out, balance drained to zero.
   - *Profile*: account age, KYC age, product, scheme.
3. **Models.** Gradient-boosted decision trees (XGBoost and LightGBM) are averaged into an ensemble. Class imbalance (only 2.8% are mules) is handled with `scale_pos_weight`, and early stopping watches PR-AUC.
4. **Explanations.** SHAP values show which signals pushed each account's score up or down.

Top signals: number of counterparties, KYC age, account age, product type, number of senders, hub counterparties, busiest day, and top sender share.

A plain-language walkthrough is in the [technical guide (PDF)](docs/FreezeDesk_Technical_Guide.pdf).

---

## Honesty checks

| Check | What it guards against | Outcome |
|---|---|---|
| Post-investigation columns removed | `account_status = frozen`, freeze dates, flag date and alert reason reveal the answer | removed |
| **Leak check** (`leak_check.py`) | the model learning "this account went quiet after being frozen" | removing time-extent signals moved ROC-AUC only from 0.947 to 0.946, so the model isn't relying on it |
| **Fair-cutoff mode** (`--cutoff`) | the model using data from after the decision point | each mule is cut at its flag date; normal accounts are cut at a matched random date; KYC, mobile and address updates after the cutoff are ignored |
| Threshold chosen on validation data | tuning on the test set | test set untouched |
| Time-based test | random splits overstate performance | reported alongside the random split |
| Fairness by gender and branch type | biased false alarms | reported every run; gender is never a model input |

---

## Quick start

```bash
git clone https://github.com/akshatkumark94-dotcom/Freezedesk.git
cd Freezedesk
pip install -e ".[data]"

# 1. Data: needs a Kaggle account and API token in ~/.kaggle/kaggle.json
kaggle datasets download -d abhyudayrbih/rbih-nfpc-phase-2 -p data/raw --unzip

# 2. Build features (about 20-45 min, about 3 GB RAM, about 25 GB free disk)
python -m freezedesk.build_features data/raw --cutoff --extra --out data/processed/features_v2.parquet

# 3. Train and evaluate
python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v3
```

Outputs go to `reports/` (metrics, SHAP importance) and `models/`.

| Command | Purpose |
|---|---|
| `python -m freezedesk.inspect_data data/raw` | summarise every table: columns, sample rows and codes |
| `python -m freezedesk.build_features ...` | raw data to one feature row per account. Options: `--cutoff`, `--extra`, `--memory 3GB`, `--threads 2` |
| `python -m freezedesk.leak_check data/raw` | test whether scores depend on post-flag inactivity |
| `python -m freezedesk.train ...` | train XGBoost, LightGBM and the ensemble; write metrics, SHAP and fairness. Options: `--tag`, `--drop-extra` |

---

## Project structure

```
Freezedesk/
├── src/freezedesk/
│   ├── inspect_data.py     # dataset summary
│   ├── build_features.py   # DuckDB pipeline: buckets, signals, graph, cutoff mode
│   ├── leak_check.py       # leakage diagnostics
│   └── train.py            # models, evaluation, SHAP, fairness
├── docs/
│   ├── FreezeDesk_Technical_Guide.pdf
│   ├── img/results.png
│   └── results/            # raw outputs of each run
├── data/                   # local only (git-ignored)
├── pyproject.toml
└── requirements.txt
```

**Stack:** Python · DuckDB · pandas · NumPy · PyArrow · scikit-learn · XGBoost · LightGBM

---

## Roadmap

- [x] Real-data pipeline that fits in 8 GB RAM
- [x] XGBoost and LightGBM baseline, compared with the published benchmark
- [x] Leak check and fair-cutoff evaluation
- [x] Graph, cash, IP and time-window signals, plus the ensemble
- [ ] Results dashboard: flagged accounts with reasons, threshold slider, fairness view
- [ ] Graph neural network (GraphSAGE) on the money network
- [ ] Scoring API (FastAPI) for integration with core banking
- [ ] Full FreezeDesk workbench: proportional holds, customer notice clocks, audit trail

---

## Data and licence notes

- Dataset: [RBIH NFPC Phase 2 on Kaggle](https://www.kaggle.com/datasets/abhyudayrbih/rbih-nfpc-phase-2), released by the Reserve Bank Innovation Hub. The data is **not** included in this repository. Download it yourself and follow its terms.
- Personal fields (name, phone, address) are never used as model inputs.
- This is a research and portfolio project, not a production fraud system. Any real deployment would need bank data, model-risk review and human sign-off on every action.

---

**Author:** Akshat Kumar

# FreezeDesk

**Money-mule detection for Indian banks, trained and tested on real bank data.**

Fraudsters move stolen money through *mule accounts*: accounts that are rented, sold, or opened by people who were tricked. Banks then freeze accounts too broadly, which hurts innocent customers, or too slowly, after the money has already left.

FreezeDesk is a fraud-operations workbench built around that problem. This repository contains its core: the **Involvement Score**. The score rates every account from 0 to 1 for how likely it is to be a mule, and lists the signals behind that score so a human officer can decide what to do.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Models](https://img.shields.io/badge/models-XGBoost%20%7C%20LightGBM-orange) ![Data](https://img.shields.io/badge/data-RBIH%20NFPC%20(real%20bank%20data)-green)

---

## Results

Evaluated on the RBIH NFPC dataset: real Indian bank data covering 160,153 accounts and about 400 million transactions, of which 96,091 accounts are labelled. Scores are from **5-fold cross-validation**, shown as mean ± standard deviation.

![FreezeDesk vs published benchmark](docs/img/results.png)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Paper: XGBoost ([arXiv 2610.21314](https://arxiv.org/abs/2610.21314)) | 0.954 | 0.732 | |
| Paper: LightGBM | 0.948 | 0.733 | 0.680 |
| **FreezeDesk ensemble, same setup as paper** | **0.952 ± 0.007** | **0.746 ± 0.021** | **0.791 ± 0.006** |
| **FreezeDesk ensemble, strict fair-cutoff** | 0.946 ± 0.008 | 0.724 ± 0.026 | 0.737 ± 0.022 |
| Paper: RelGNN (graph neural network) | 0.985 | 0.860 | 0.793 |

- **The same-setup score beats the paper's tree models** on PR-AUC and F1, and matches them on ROC-AUC. The PR-AUC gain is within the fold-to-fold spread, so treat it as "on par or slightly better".
- **The strict score** judges each account only on data from before its cutoff date (see [Honesty checks](#honesty-checks)), and still sits close to the published numbers.
- **Operational view** (strict setup, 5-fold average): 75% of flagged accounts are real mules, 72% of mules are caught, and **0.69% of innocent accounts are flagged**.
- **Time split** (train on older accounts, test on the newest 20%): PR-AUC 0.69, 81% precision, and the top 1% of scores are 86% mules.
- **Progress across versions:** PR-AUC went from 0.691 in v1 to **0.746** in v4. The gain came from fair-cutoff evaluation, alert-reason signals and guilt-by-association signals.

Full outputs for every run: [`docs/results/`](docs/results)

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
2. **125 signals per account**, grouped into:
   - *People*: counterparties, senders, top sender share.
   - *Money flow*: same-day pass-through, out/in ratio.
   - *Amount style*: round amounts, amounts just under the ₹50k reporting line.
   - *Timing*: night activity, bursts, the first and last 30 days.
   - *Channels*: UPI, IMPS, cheque and so on.
   - *Graph*: hub counterparties, IPs shared across accounts.
   - *Cash and balance*: cash-out, balance drained to zero.
   - *Profile*: account age, KYC age, product, scheme.
   - *Alert-reason signals*: dormant-then-reactivated, income mismatch, unusual amount for the merchant type, regular salary-like payers.
   - *Guilt by association* (built out-of-fold): share of counterparties that deal with known mules, and the branch's mule rate.
3. **Models.** Gradient-boosted decision trees (XGBoost and LightGBM) are averaged into an ensemble. Class imbalance (only 2.8% are mules) is handled with `scale_pos_weight`, and early stopping watches PR-AUC.
4. **Explanations.** SHAP values show which signals pushed each account's score up or down.

Top signals: share of income from regular salary-like payers (mules rarely have any), KYC age, product type, account age, unusual merchant amounts, number of counterparties, and dormancy gaps.

A plain-language walkthrough is in the [technical guide (PDF)](docs/FreezeDesk_Technical_Guide.pdf).

---

## Honesty checks

| Check | What it guards against | Outcome |
|---|---|---|
| Post-investigation columns removed | `account_status = frozen`, freeze dates, flag date and alert reason reveal the answer | removed |
| **Leak check** (`leak_check.py`) | the model learning "this account went quiet after being frozen" | removing time-extent signals moved ROC-AUC only from 0.947 to 0.946, so the model isn't relying on it |
| **Fair-cutoff mode** (`--cutoff`) | the model using data from after the decision point | each mule is cut at its flag date; normal accounts are cut at a matched random date; KYC, mobile and address updates after the cutoff are ignored |
| Association signals built out-of-fold | an account seeing its own label through its neighbours | every account's association signals use only other folds' labels |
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
python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v4

# 3b. Stronger run: two-step network signals + CatBoost + Optuna tuning
pip install -e ".[boost]"
python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v5 --tune 30
```

The v5 options:
- **Two-step network signals** (on by default): known mules that share a small counterparty with the account, an Adamic-Adar weighted mule count, and mule exposure one ring further out. All are computed out-of-fold, like the other association signals. A label-shuffle test drops the score to the base rate, so they do not leak labels.
- **CatBoost** joins XGBoost and LightGBM, and the ensemble is the plain average of all three (`--select` lets validation data drop models; it proved noisy, so it is off by default).
- **`python -m freezedesk.blend --tag v5`** recomputes cross-validation scores for every way of combining the models from the saved out-of-fold predictions, with no retraining.
- **`--tune N`** runs Optuna (N trials per model) on the oldest 80% of accounts only, so the time-split test stays untouched. Parameters are saved to `reports/params_<tag>.json`, and `--params` reuses them.

```bash
# 3c. Graph neural network on the money network (CPU, about 2.5 GB RAM)
pip install -e ".[gnn]"
python -m freezedesk.gnn data/raw --features data/processed/features_v2.parquet --tag g1 --trees-tag v4
```

The GNN (`gnn.py`, pure PyTorch, no extra graph library):
- **Graph:** accounts linked through counterparties shared by 2 to 500 accounts (bigger hubs such as merchants are dropped, `--max-deg`).
- **Model:** GraphSAGE-style message passing. In each of two rounds an account averages what the accounts it shares counterparties with look like, and mixes that with its own features. Inputs are the account features only: no labels and no association signals.
- **Same folds as the trees** (same split and seed), so `--trees-tag` blends the two account by account. The blend rule is fixed in advance: an equal-weight rank average of the GNN and the tree ensemble. Early stopping uses a slice of each training fold, never the test fold.
- **Leak test:** with shuffled labels the GNN scores PR-AUC 0.04 to 0.06 against a base rate of 0.027.
- Writes `data/processed/gnn_oof_<tag>.parquet`, `gnn_scores_<tag>.parquet` (unlabelled accounts) and `reports/metrics_gnn_<tag>.json`.

Outputs go to `reports/` (metrics, SHAP importance), `models/`, and `data/processed/`
(out-of-fold predictions plus a score and top-3 reasons for every account).

```bash
# 4. Open the dashboard in your browser
pip install -e ".[dashboard]"
python -m freezedesk.dashboard.prepare --tag v4   # once per model run, a few minutes
python -m freezedesk.dashboard --tag v4
```

The prepare step precomputes weekly activity, the money-network lookups and the alert queue, so every page opens in about a second instead of scanning hundreds of millions of transactions on each click.

![Account investigation page](docs/img/dashboard_account.png)
<sub>Screenshot on synthetic test data.</sub>

The dashboard is a formal officer console (navy top bar with the model run, threshold and signed-in officer; add `--org "Bank name"` to show an organisation). It has ten pages, in two sections (Model and Operations):
- **Overview**: headline numbers, the benchmark comparison, score separation and accounts by risk band.
- **Compare runs**: every trained run side by side (ROC-AUC, PR-AUC with fold spread, F1, time split), PR curves overlaid, against the paper's numbers.
- **Threshold explorer**: a live trade-off between mules caught and innocent accounts flagged.
- **Why the model decides**: SHAP signals, and mules vs normal accounts on any signal.
- **Fairness**: false alarms by gender, branch type, scheme and product.
- **Alert queue**: ranked accounts with reasons and case status (Open, Escalated, Cleared). Tick several rows to escalate, clear, open them as cases, or download their PDF case reports as one .zip.
- **Account investigation**: up to six accounts open at once as case tabs. Each has a score gauge, the top reasons in plain English, weekly money in and out, a drawing of the money network (shared counterparties and known mules), a money trail that follows shared counterparties two steps out to known mules (hover any node for an account card, click it to open that account as a new case), the officer's decision (which updates the case status), and a one-page PDF case report.
- **Holds and deadlines**: every lien with its deadlines (overdue, due soon, done) and buttons to record each step.
- **Audit log**: every officer action, with a live check that the hash chain is intact.
- **Ring investigation**: starting from one account, gathers every account tied to it through several small shared counterparties, draws the ring, and lets the officer decide on the whole group at once.

### Holds: Hold Calculator, Clock Engine, Audit log

- **Hold Calculator** (`holds.py`, and the "Hold calculator" box in each case): the officer ticks the disputed credits from the victim's complaint (FreezeDesk pre-ticks credits from counterparties that also deal with other known mules). It then traces how much of that money is still in the account under four standard rules: victim first (lowest intermediate balance), first in first out, last in first out and pro-rata. The officer places a lien for that amount instead of freezing the whole account, as the MHA SOP (January 2026) asks.
  `python -m freezedesk.holds --tag v4` measures it on every flagged account: money locked by a whole-account freeze vs a lien under each rule.
- **Clock Engine** (`clock.py`, page "Holds and deadlines"): every hold gets its clocks from `rules/india_holds_2026.json`: release small holds (under Rs 50,000, no court order) within 90 days, answer grievances within 15 days, lien no larger than the disputed amount, plus bank-policy defaults (notify the customer, get a magistrate order for police requests, review open holds). Each rule cites its source and says whether it is law / SOP or an editable bank policy. `python -m freezedesk.clock --date 2027-01-31` shows what will be overdue on any date.
- **Audit log** (`audit.py`, page "Audit log"): every decision and hold action is appended to `data/processed/audit_log.jsonl`, each entry chained to the one before by a SHA-256 hash. `python -m freezedesk.audit verify` detects any edit, deletion or reordering and names the first broken entry.

Re-run `python -m freezedesk.dashboard.prepare --tag v4` once to build the ledgers the Hold Calculator reads (`--ledger-top N` keeps the top N accounts, default 3,000).

### Scoring API

A bank's systems call FreezeDesk over HTTP and get back a score, the top 3 reasons and, for a ledger, the lien amount.

```bash
pip install -e ".[api]"
python -m freezedesk.export data/raw --tag v4      # once: packages the run as models/bundle_v4/
python -m freezedesk.api --tag v4                  # http://127.0.0.1:8000/docs (interactive docs)
python -m freezedesk.api.loadtest --tag v4         # latency report, in a second window
```

| Endpoint | What it returns |
|---|---|
| `GET /v1/accounts/{id}/score` | score, band, flagged, top 3 reasons in plain English |
| `POST /v1/score/batch` | the same for up to 1,000 accounts |
| `POST /v1/score` | score for a new account from its raw features (missing ones are allowed) |
| `POST /v1/hold` | lien amount under each tracing rule, from a ledger with disputed credits ticked |
| `GET /v1/model`, `GET /health` | model run, threshold, training date |

Set `FREEZEDESK_API_KEY` to require an `X-API-Key` header. Every call is logged to `data/processed/api_log.jsonl`.
`export` also precomputes every stored account's score and SHAP reasons (`cache.parquet`), so lookups do not recompute SHAP; `python -m freezedesk.export --tag v4 --cache-only` rebuilds just the cache. Add `?reasons=false` to any score call when only the score is needed.
Latency on the real data, on an 8 GB laptop: lookups p99 5.3 ms (1 client) and 7.6 ms (4 parallel clients, 938 requests/s); real-time scoring of a new account with live reasons p99 11.9 ms and 47.1 ms. Target was 50 ms. See `docs/results/api_latency_v4.txt`.

| Command | Purpose |
|---|---|
| `python -m freezedesk.inspect_data data/raw` | summarise every table: columns, sample rows and codes |
| `python -m freezedesk.build_features ...` | raw data to one feature row per account. Options: `--cutoff`, `--extra`, `--memory 3GB`, `--threads 2` |
| `python -m freezedesk.leak_check data/raw` | test whether scores depend on post-flag inactivity |
| `python -m freezedesk.gnn ...` | graph neural network, same folds as the trees, optional blend. Options: `--trees-tag`, `--hidden`, `--layers`, `--epochs`, `--seeds`, `--max-deg`, `--threads` |
| `python -m freezedesk.train ...` | train XGBoost, LightGBM, CatBoost and the ensemble; write metrics, SHAP and fairness. Options: `--tag`, `--drop-extra`, `--tune N`, `--params FILE`, `--models`, `--no-two-step` |

---

## Project structure

```
Freezedesk/
├── src/freezedesk/
│   ├── inspect_data.py     # dataset summary
│   ├── build_features.py   # DuckDB pipeline: buckets, signals, graph, cutoff mode
│   ├── leak_check.py       # leakage diagnostics
│   ├── association.py      # out-of-fold guilt-by-association signals
│   ├── train.py            # models, CV, SHAP, fairness, per-account scores
│   ├── blend.py            # rescore saved out-of-fold predictions
│   ├── gnn.py              # graph neural network on the money network
│   ├── holds.py            # Hold Calculator: lien only the traced money
│   ├── clock.py            # Clock Engine: deadlines per hold
│   ├── audit.py            # hash-chained audit log
│   ├── export.py           # package a run as a model bundle
│   ├── api/                # FastAPI Scoring API + load test
│   ├── rules/              # hold rules with sources (india_holds_2026.json)
│   └── dashboard/          # Streamlit officer workspace
├── docs/
│   ├── FreezeDesk_Technical_Guide.pdf
│   ├── img/results.png
│   └── results/            # raw outputs of each run
├── data/                   # local only (git-ignored)
├── pyproject.toml
└── requirements.txt
```

**Stack:** Python · DuckDB · pandas · NumPy · PyArrow · scikit-learn · XGBoost · LightGBM · PyTorch · Streamlit · Plotly · FastAPI

---

## Roadmap

Full plan with the benchmark each module must beat: [ROADMAP.md](ROADMAP.md)


- [x] Real-data pipeline that fits in 8 GB RAM
- [x] XGBoost and LightGBM baseline, compared with the published benchmark
- [x] Leak check and fair-cutoff evaluation
- [x] Graph, cash, IP and time-window signals, plus the ensemble
- [x] Alert-reason and guilt-by-association signals, 5-fold CV; beats the published tree-model benchmark
- [x] Results dashboard: alert queue with reasons, account investigation, threshold explorer, fairness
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

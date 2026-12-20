<div align="center">

# 🛡️ FreezeDesk

### Catch the mule. Freeze only the stolen money. Prove every step.

**An end-to-end money-mule detection and response workbench for Indian banks,<br/>trained and tested on real bank data (RBIH NFPC: 160,153 accounts, ~400 million transactions).**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/data-RBIH%20NFPC%20real%20bank%20data-2F7D4F)
![PR-AUC](https://img.shields.io/badge/PR--AUC-0.746-1F3A5F)
![API p99](https://img.shields.io/badge/API%20p99-5.3%20ms-1F3A5F)
![Runs on](https://img.shields.io/badge/runs%20on-an%208%20GB%20laptop-B7791F)

[The problem](#problem) · [Results](#results) · [How it works](#how) · [Modules](#modules) · [Try the demo](#demo) · [Quick start](#quickstart) · [Honesty checks](#honesty)

**▶️ [Watch the 1-minute demo video](docs/video/FreezeDesk_demo.mp4)**

</div>

---

<a id="problem"></a>

## 🎯 The problem

Fraudsters never keep stolen money in their own accounts. They push it through **mule accounts**: accounts that are rented, sold, or opened by people who were tricked. By the time a victim complains, the money has already hopped through several mules.

Banks are stuck between two bad options:

| Freeze too slowly | Freeze too broadly |
|---|---|
| The money is gone before anyone acts. | Whole accounts are locked: salaries, savings, rent, all of it. Innocent customers suffer, and the bank faces complaints and court orders. |

**FreezeDesk sits in the middle.** It finds likely mules early, explains *why* in plain English, works out exactly how much of the money in an account is traceable to the fraud, keeps track of every legal deadline, and records every officer action in a tamper-evident log. The model only recommends; a human officer decides every hold.

---

<a id="results"></a>

## 📊 Results at a glance

Every module is measured against the best published result or, where none exists, against how banks work today.

| Module | What we measured | Benchmark | FreezeDesk |
|---|---|---|---|
| 🧠 **Involvement Score** | PR-AUC, 5-fold CV, real data | 0.733 (best published tree model, [arXiv 2610.21314](https://arxiv.org/abs/2610.21314)) | **0.746 ± 0.021** |
| 🧠 **Involvement Score** | F1 | 0.680 | **0.791 ± 0.006** |
| 💰 **Hold Calculator** | Innocent money freed vs a whole-account freeze, 2,994 flagged accounts | ₹0 freed (whole-account freeze) | **₹648 crore to ₹1,100 crore freed (23% to 39%)** |
| ⚡ **Scoring API** | p99 latency per account, real data, 8 GB laptop | 50 ms target | **5.3 ms** (lookup) · **11.9 ms** (new account, live reasons) |
| ⏱️ **Clock Engine** | Deadlines computed per hold | tracked by hand | **100%, each rule linked to its source** |
| 🔗 **Audit log** | Edits, deletions or reordering detected | not detected | **every one, down to the exact entry** |

<details>
<summary><b>Full model results</b> (click to expand)</summary>

<br/>

![FreezeDesk vs published benchmark](docs/img/results.png)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Paper: XGBoost | 0.954 | 0.732 | |
| Paper: LightGBM | 0.948 | 0.733 | 0.680 |
| **FreezeDesk, same setup as the paper** | **0.952 ± 0.007** | **0.746 ± 0.021** | **0.791 ± 0.006** |
| **FreezeDesk, strict fair-cutoff setup** | 0.946 ± 0.008 | 0.724 ± 0.026 | 0.737 ± 0.022 |
| Paper: RelGNN (graph neural network) | 0.985 | 0.860 | 0.793 |

- **Beats the paper's tree models** on PR-AUC and F1, and matches them on ROC-AUC. The PR-AUC gain is within the fold-to-fold spread, so read it as "on par or slightly better". The F1 gain is clear.
- **Operational view** (strict setup): 75% of flagged accounts are real mules, 72% of mules are caught, and **only 0.69% of innocent accounts are flagged**.
- **Time split** (train on older accounts, test on the newest 20%): PR-AUC 0.69, 81% precision; the top 1% of scores are 86% mules.
- **Progress:** PR-AUC rose from 0.691 (v1) to 0.746 (v4) through fair-cutoff evaluation, alert-reason signals and guilt-by-association signals.

**What we tried that did not help, reported anyway:**

| Experiment | Result |
|---|---|
| v5: two-step network signals + CatBoost + Optuna | PR-AUC 0.741, no gain over v4 |
| Graph neural network (GraphSAGE-style, pure PyTorch) | 0.708 alone; 0.737 blended with the trees, no gain |

Tree models plateau around 0.745 on this data. The paper's 0.860 most likely comes from reading every individual transaction, which is the next research step.

Raw outputs of every run: [`docs/results/`](docs/results)

</details>

---

<a id="how"></a>

## ⚙️ How it works

```mermaid
flowchart LR
    subgraph DATA["1 · Data (8 GB laptop)"]
        A[(RBIH NFPC<br/>13 tables<br/>~400M rows)] --> B[DuckDB<br/>32 account buckets]
        B --> C[125 signals<br/>per account]
    end
    subgraph MODEL["2 · Model"]
        C --> D[XGBoost + LightGBM<br/>+ guilt by association]
        D --> E[Score 0-1<br/>+ top-3 SHAP reasons]
    end
    subgraph ACT["3 · Officer workbench"]
        E --> F[Alert queue]
        F --> G[Investigate<br/>money trail, rings]
        G --> H[Hold Calculator<br/>lien on traced money]
        H --> I[Clock Engine<br/>legal deadlines]
    end
    E --> J[[Scoring API<br/>bank systems]]
    G & H & I --> K[(Hash-chained<br/>audit log)]
```

1. **Preprocessing at scale.** DuckDB streams ~400 million transactions in chunks and splits them into 32 account buckets, so the full dataset runs on an **8 GB laptop**.
2. **125 signals per account:** who the account deals with, how money flows through it (same-day pass-through), amount style (round amounts, amounts just under ₹50,000), timing (night activity, dormant-then-active), channels, cash and balance behaviour, KYC and profile, and **guilt by association** (do its counterparties also deal with known mules?), built out-of-fold so no account sees its own label.
3. **Models.** XGBoost and LightGBM averaged into an ensemble, with class imbalance (2.8% mules) handled explicitly and early stopping on PR-AUC.
4. **Explanations.** SHAP values turn every score into three plain-English reasons, such as *"Share of round amounts is 0.571: raised the score by +1.29"*.

A plain-language walkthrough is in the [technical guide (PDF)](docs/FreezeDesk_Technical_Guide.pdf).

---

<a id="modules"></a>

## 🧩 The modules

### 🖥️ Officer console

A formal, bank-style dashboard with seven pages in two sections: **Model** (overview, fairness) and **Operations** (alert queue, account investigation, ring investigation, holds and deadlines, audit log).

- **Overview:** the model at the current threshold, who gets flagged, and what each threshold costs. Move the threshold slider and every number updates.

<p align="center"><img src="docs/img/overview.png" width="80%" alt="Overview: who gets flagged and what each threshold costs"/></p>

- **Fairness:** false alarms by gender, branch type, scheme and product.

<p align="center"><img src="docs/img/case_investigation.png" width="85%" alt="Account investigation"/></p>

- **Alert queue:** ranked accounts with reasons and case status. Tick many rows to escalate, clear, open as cases, or download PDF case reports as one zip.
- **Account investigation:** up to six cases open as tabs, each with a score gauge, reasons, weekly money flow, the money network, a two-step money trail to known mules, the officer's decision, and a one-page PDF case report.
- **Hover any node** in the network for an account card; click it to open that account as a new case.

<p align="center"><img src="docs/img/money_trail.png" width="55%" alt="Hover card on the money network"/></p>

- **Ring investigation:** gathers every account tied to a suspect through several small shared counterparties, and lets the officer act on the whole ring at once.

### 💰 Hold Calculator: freeze the stolen money, not the whole account

The officer ticks the disputed credits from the victim's complaint. FreezeDesk traces how much of that money is **still in the account** under four standard tracing rules, and proposes a lien for exactly that amount, as the MHA SOP of January 2026 asks.

| Rule | Which money leaves first |
|---|---|
| **Victim first** (lowest intermediate balance) | clean money; holds the most for the victim |
| First in, first out | the oldest money |
| Last in, first out | the newest money |
| Pro-rata | a fair share of both, every time |

<p align="center"><img src="docs/img/hold_calculator.png" width="80%" alt="Hold Calculator"/></p>

On 2,994 flagged accounts in the real data, a whole-account freeze locks **₹2,830 crore**. A lien on the traced money releases **₹648 crore** (victim first) to **₹1,100 crore** (FIFO or pro-rata) of innocent money. [Details](docs/results/holds_v4.txt)

### ⏱️ Clock Engine: no deadline missed

Every hold starts several clocks, read from a rules file ([`rules/india_holds_2026.json`](src/freezedesk/rules/india_holds_2026.json)) in which each rule cites its source and is marked as **law / SOP** or an **editable bank policy**:

- release holds under ₹50,000 within **90 days** if no court order arrives (MHA SOP)
- answer a customer grievance within **15 days**, or it escalates (MHA SOP)
- keep the lien **within the disputed amount** (MHA SOP)
- notify the customer, get a magistrate's order for police requests, review open holds (bank policy defaults)

<p align="center"><img src="docs/img/holds_deadlines.png" width="85%" alt="Holds and deadlines"/></p>

### 🔗 Audit log: tamper-evident by design

Every decision and hold action is one line in `audit_log.jsonl`, carrying the **SHA-256 hash of the line before it**. Change, delete or reorder any past entry and the chain breaks; `python -m freezedesk.audit verify` names the first broken entry.

<p align="center"><img src="docs/img/audit_log.png" width="85%" alt="Audit log"/></p>

### ⚡ Scoring API: plug into core banking

A FastAPI service that a bank's systems call to get a score, a risk band, the top 3 reasons and a lien amount.

| Endpoint | Returns |
|---|---|
| `GET /v1/accounts/{id}/score` | score, band, flagged, top 3 reasons in plain English |
| `POST /v1/score/batch` | the same for up to 1,000 accounts |
| `POST /v1/score` | a score for a brand-new account from its raw features |
| `POST /v1/hold` | the lien under each tracing rule, from a ledger |
| `GET /v1/model`, `GET /health` | model run, threshold, training date |

Optional API key (`FREEZEDESK_API_KEY`), every call logged, interactive docs at `/docs`.

| Real data, 8 GB laptop | 1 client | 4 parallel clients |
|---|---|---|
| Lookup (known account) | p99 **5.3 ms** | p99 **7.6 ms** · 938 req/s |
| Real-time (new account, live SHAP) | p99 **11.9 ms** | p99 **47.1 ms** |

[Full load-test output](docs/results/api_latency_v4.txt)

<sub>Screenshots use synthetic test data. No real customer data appears in this repository.</sub>

---

<a id="demo"></a>

## 🎬 Try the demo (no download, about 2 minutes)

```bash
git clone https://github.com/akshatkumark94-dotcom/Freezedesk.git
cd Freezedesk
pip install -r requirements.txt
python -m freezedesk.demo
```

This invents a small bank of 5,000 accounts in the same file layout as the real dataset, with ordinary customers and mule rings, then runs the full pipeline (features, models, Scoring API bundle, console) and opens the officer console in your browser. Every account in the demo is made up, and the demo's scores say nothing about real-data performance: see [Results](#results) for that.

| Command | What it does |
|---|---|
| `python -m freezedesk.demo` | build the demo bank and open the console |
| `python -m freezedesk.demo --launch-only` | open the console again later |
| `python -m freezedesk.api --tag demo` | start the Scoring API on the demo bank |
| `python -m freezedesk.demo --accounts 20000 --seed 3` | a bigger or different bank |

---

<a id="quickstart"></a>

## 🚀 Quick start (real data)

```bash
git clone https://github.com/akshatkumark94-dotcom/Freezedesk.git
cd Freezedesk
pip install -r requirements.txt

# 1. Get the data (needs a Kaggle account and API token)
kaggle datasets download -d abhyudayrbih/rbih-nfpc-phase-2 -p data/raw --unzip

# 2. Build features (about 20-45 min, ~3 GB RAM, ~25 GB free disk)
python -m freezedesk.build_features data/raw --extra --out data/processed/features_full.parquet

# 3. Train and evaluate
python -m freezedesk.train data/raw --features data/processed/features_full.parquet --tag v4

# 4. Open the officer console
python -m freezedesk.dashboard.prepare --tag v4
python -m freezedesk.dashboard --tag v4

# 5. Start the Scoring API  ->  http://127.0.0.1:8000/docs
python -m freezedesk.export data/raw --tag v4
python -m freezedesk.api --tag v4
```

<details>
<summary><b>All commands</b></summary>

<br/>

| Command | What it does |
|---|---|
| `python -m freezedesk.inspect_data data/raw` | summarise every table |
| `python -m freezedesk.build_features ...` | raw data to one row per account. `--cutoff` for the strict fair-cutoff setup, `--extra` for cash, balance and IP signals, `--memory 3GB`, `--threads 2` |
| `python -m freezedesk.leak_check data/raw` | test whether scores depend on post-flag inactivity |
| `python -m freezedesk.train ...` | 5-fold CV, time split, SHAP, fairness, a score for every account. `--models`, `--tune N`, `--params FILE`, `--no-two-step`, `--drop-extra` |
| `python -m freezedesk.blend --tag v5 [--gnn g1]` | rescore saved out-of-fold predictions for every model combination |
| `python -m freezedesk.gnn ...` | graph neural network on the same folds (`pip install -e ".[gnn]"`) |
| `python -m freezedesk.holds --tag v4` | Hold Calculator benchmark vs whole-account freeze |
| `python -m freezedesk.clock --date 2027-01-31` | every hold's deadlines on any date |
| `python -m freezedesk.audit verify` | check the audit chain is intact |
| `python -m freezedesk.export data/raw --tag v4` | package a run for the API (`--cache-only` rebuilds the reasons cache) |
| `python -m freezedesk.api.loadtest --tag v4` | API latency report |
| `python -m pytest tests` | unit tests for holds, clocks, audit and the API |

</details>

---

<a id="honesty"></a>

## 🔍 Honesty checks

A fraud model that looks good by cheating is worse than useless. These guards are built in:

| Check | What it guards against | Outcome |
|---|---|---|
| Post-investigation columns removed | freeze dates, flag date and alert reason give the answer away | removed |
| Leak check | the model learning "this account went quiet after being frozen" | ROC-AUC moved only 0.947 → 0.946 |
| Fair-cutoff mode | using data from after the decision point | each account judged only on data before its cutoff |
| Out-of-fold association signals | an account seeing its own label through its neighbours | only other folds' labels are used |
| Label-shuffle tests | hidden leaks in network signals and the GNN | scores drop to the base rate |
| Threshold chosen on validation data | tuning on the test set | test set untouched |
| Time-based test | random splits overstating performance | reported alongside |
| Fairness report | biased false alarms | false alarms by gender and branch type every run; gender is never a model input |
| Negative results kept | cherry-picking | v5 and the GNN are reported even though they did not help |

---

## 🗂️ Project structure

```
Freezedesk/
├── src/freezedesk/
│   ├── build_features.py   # DuckDB pipeline: buckets, 125 signals, cutoff mode
│   ├── association.py      # out-of-fold guilt-by-association signals
│   ├── train.py            # models, CV, SHAP, fairness, per-account scores
│   ├── blend.py · gnn.py   # model experiments
│   ├── holds.py            # Hold Calculator
│   ├── clock.py            # Clock Engine
│   ├── rules/              # hold rules with their sources
│   ├── audit.py            # hash-chained audit log
│   ├── export.py           # package a run for serving
│   ├── demo.py             # invented demo bank + one-command demo
│   ├── api/                # FastAPI Scoring API + load test
│   └── dashboard/          # Streamlit officer console + PDF case reports
├── tests/                  # unit tests
├── docs/
│   ├── FreezeDesk_Technical_Guide.pdf
│   ├── img/                # screenshots and charts
│   └── results/            # raw output of every run
└── data/                   # local only, never committed
```

**Built with:** Python · DuckDB · pandas · PyArrow · scikit-learn · XGBoost · LightGBM · PyTorch · SHAP (via XGBoost) · Streamlit · Plotly · ReportLab · FastAPI

---

## 🛣️ What's next

- [x] Real-data pipeline that fits in 8 GB RAM
- [x] Involvement Score that beats the published tree-model benchmark
- [x] Officer console: queue, investigation, money trail, rings, PDF reports
- [x] Hold Calculator, Clock Engine and hash-chained audit log
- [x] Scoring API under 50 ms
- [x] One-command demo mode on invented data
- [ ] Hosted public demo
- [ ] CashOut Guard: spot accounts about to cash out, before the money leaves
- [ ] Transaction-sequence model to close the gap to the paper's graph model

---

## 📜 Data and responsible use

- **Dataset:** [RBIH NFPC Phase 2 on Kaggle](https://www.kaggle.com/datasets/abhyudayrbih/rbih-nfpc-phase-2), released by the Reserve Bank Innovation Hub. The data is **not** in this repository; download it yourself and follow its terms.
- Personal fields (name, phone, address) are never model inputs, and gender is used only to check fairness.
- The hold rules summarise the MHA SOP (January 2026) and court rulings as reported; check them with a legal team before any real use.
- This is a research and portfolio project, not a production fraud system. Real deployment needs bank data, model-risk review and human sign-off on every action.

---

## 📄 License

[MIT](LICENSE) © 2026 Akshat Kumar. The RBIH NFPC dataset has its own terms and is not covered by this license.

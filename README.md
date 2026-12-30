<img src="docs/img/banner.png" alt="FreezeDesk: catch the mule, freeze only the stolen money, prove every step" width="100%"/>

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://freezedesk.streamlit.app/)
[![Tests](https://github.com/akshatkumark94-dotcom/Freezedesk/actions/workflows/tests.yml/badge.svg)](https://github.com/akshatkumark94-dotcom/Freezedesk/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quickstart)
[![Real bank data](https://img.shields.io/badge/data-RBIH%20NFPC%20real%20bank%20data-2F7D4F)](#data)
[![PR-AUC](https://img.shields.io/badge/PR--AUC-0.746-1F3A5F)](#results)
[![API p99](https://img.shields.io/badge/API%20p99-5.3%20ms-1F3A5F)](#api)
[![8 GB laptop](https://img.shields.io/badge/runs%20on-an%208%20GB%20laptop-B7791F)](#how)
[![License: MIT](https://img.shields.io/badge/license-MIT-5B6B80)](LICENSE)

**FreezeDesk** is an end-to-end workbench for catching money-mule accounts in Indian banks and responding fairly. It scores every account, explains each score in plain English, works out how much of the balance is really stolen money, tracks every legal deadline on a hold, and records each officer action in a log that cannot be quietly edited. It was built and tested on the RBIH NFPC dataset: 160,153 real bank accounts and about 400 million transactions.

> **[Open the live demo](https://freezedesk.streamlit.app/)** in your browser, nothing to install. It runs on an invented bank.
>
> **Or run it yourself in two minutes, no data download:**
> ```bash
> git clone https://github.com/akshatkumark94-dotcom/Freezedesk.git && cd Freezedesk
> pip install -r requirements.txt
> python -m freezedesk.demo
> ```
> ▶️ Or [watch the 1-minute demo video](docs/video/FreezeDesk_demo.mp4).

**On this page:** [The problem](#problem) · [Results](#results) · [How it works](#how) · [The console](#modules) · [Try the demo](#demo) · [Quick start](#quickstart) · [FAQ](#faq) · [Honesty checks](#honesty)

---

<a id="problem"></a>

## The problem

Fraudsters never keep stolen money in their own accounts. They push it through **mule accounts**: accounts that are rented, sold, or opened by people who were tricked. By the time a victim complains, the money has already hopped through several mules.

Banks are stuck between two bad options:

| Freeze too slowly | Freeze too broadly |
|---|---|
| The money is gone before anyone acts. | Whole accounts are locked: salaries, savings, rent, all of it. Innocent customers suffer, and the bank faces complaints and court orders. |

**FreezeDesk sits in the middle.** It finds likely mules early, explains *why*, holds only the money traced to the fraud, and keeps a provable record of every step. The model only recommends; a human officer decides every hold.

---

<a id="results"></a>

## Results at a glance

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

## How it works

<img src="docs/img/how_it_works.gif" alt="The life of one case: score, explain, investigate, hold, deadlines, prove, on top of a data pipeline that runs on an 8 GB laptop" width="100%"/>

<details>
<summary><b>Under the hood</b> (click to expand)</summary>

<br/>

| Stage | What happens |
|---|---|
| **Data at scale** | DuckDB streams ~400 million transactions in chunks and splits them into 32 account buckets, so the full dataset runs on an **8 GB laptop**. |
| **125 signals per account** | who the account deals with, how money flows through it (same-day pass-through), amount style (round amounts, amounts just under ₹50,000), timing (night activity, dormant-then-active), channels, cash and balance behaviour, KYC and profile, and **guilt by association** (do its counterparties also deal with known mules?), built out-of-fold so no account sees its own label. |
| **Models** | XGBoost and LightGBM averaged into an ensemble, with class imbalance (2.8% mules) handled explicitly and early stopping on PR-AUC. |
| **Explanations** | SHAP values turn every score into three plain-English reasons, such as *"Share of round amounts is 0.571: raised the score by +1.29"*. |

A plain-language walkthrough is in the [technical guide (PDF)](docs/FreezeDesk_Technical_Guide.pdf).

</details>

---

<a id="modules"></a>

## The console, section by section

A bank-style officer console with seven pages. Every clip below is recorded on the invented demo bank, so you can reproduce it with `python -m freezedesk.demo`.

### Overview: what the model catches

Accounts flagged, mules caught, and innocent customers flagged at the current threshold. Move the threshold and every number and chart updates, so the trade-off is visible before anyone acts.

<img src="docs/clips/overview.gif" alt="Overview page: moving the threshold updates every number" width="100%"/>

### Alert queue: riskiest first

Every account ranked by score, with its top reasons and case status. Filter to new cases nobody has labelled yet, tick many rows to escalate or clear them, or download PDF case reports as one zip.

<img src="docs/clips/queue.gif" alt="Alert queue" width="100%"/>

### Case investigation: why this account?

Up to six cases open at once. Each shows the score, the three reasons behind it, its profile, and its money in and out week by week. Download a one-page PDF case report for the file.

<img src="docs/clips/case.gif" alt="Opening an account as a case" width="100%"/>

### Money trail: who it deals with

The direct money network (hover any account for its card, click to open it as a case) and a trail that follows the money two steps out to known mules. **Ring investigation** gathers every account tied to a suspect through small shared counterparties, so an officer can act on the whole ring at once.

<img src="docs/clips/trail.gif" alt="Money network and two-step money trail" width="100%"/>

### Hold Calculator: freeze the stolen money, not the whole account

The officer ticks the disputed credits from the victim's complaint. FreezeDesk traces how much of that money is **still in the account** under four standard tracing rules, and proposes a lien for exactly that amount, as the MHA SOP of January 2026 asks.

| Rule | Which money leaves first |
|---|---|
| **Victim first** (lowest intermediate balance) | clean money; holds the most for the victim |
| First in, first out | the oldest money |
| Last in, first out | the newest money |
| Pro-rata | a fair share of both, every time |

<img src="docs/clips/hold.gif" alt="Hold Calculator: comparing tracing rules and placing a lien" width="100%"/>

On 2,994 flagged accounts in the real data, a whole-account freeze locks **₹2,830 crore**. A lien on the traced money releases **₹648 crore** (victim first) to **₹1,100 crore** (FIFO or pro-rata) of innocent money. [Details](docs/results/holds_v4.txt)

### Clock Engine: no deadline missed

Every hold starts several clocks, read from a rules file ([`rules/india_holds_2026.json`](src/freezedesk/rules/india_holds_2026.json)) in which each rule cites its source and is marked as **law / SOP** or an **editable bank policy**:

- release holds under ₹50,000 within **90 days** if no court order arrives (MHA SOP)
- answer a customer grievance within **15 days**, or it escalates (MHA SOP)
- keep the lien **within the disputed amount** (MHA SOP)
- notify the customer, get a magistrate's order for police requests, review open holds (bank policy defaults)

<img src="docs/clips/deadlines.gif" alt="Holds and deadlines" width="100%"/>

### Audit log: tamper-evident by design

Every decision and hold action is one line in `audit_log.jsonl`, carrying the **SHA-256 hash of the line before it**. In the clip, an entry is edited directly in the file, and the console catches it at once. `python -m freezedesk.audit verify` does the same from the command line.

<img src="docs/clips/audit.gif" alt="Audit log catching an edited entry" width="100%"/>

<a id="api"></a>

### Scoring API: plug into core banking

A FastAPI service that a bank's systems call to get a score, a risk band, the top 3 reasons and a lien amount.

<img src="docs/clips/api.gif" alt="Calling the Scoring API" width="100%"/>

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

<sub>All clips use invented demo accounts. No real customer data appears in this repository.</sub>

---

<a id="demo"></a>

## Try the demo (no download, about 2 minutes)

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

## Quick start (real data)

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

<a id="faq"></a>

## FAQ

<details>
<summary><b>Is this real bank data?</b></summary>

<br/>The model results come from the RBIH NFPC dataset released by the Reserve Bank Innovation Hub: 160,153 real accounts and about 400 million transactions, with personal details masked. That data is not in this repository. The clips, screenshots and `python -m freezedesk.demo` use an invented bank instead, so anyone can try the console without the dataset.
</details>

<details>
<summary><b>How does it compare with published results?</b></summary>

<br/>On the same setup as the published benchmark ([arXiv 2610.21314](https://arxiv.org/abs/2610.21314)), FreezeDesk reaches PR-AUC 0.746 and F1 0.791, against 0.733 and 0.680 for the paper's best tree model. The paper's graph neural network (RelGNN) is still ahead at 0.860, and this README says so. The response side (Hold Calculator, Clock Engine, audit log) has no published equivalent, so it is measured against how banks work today.
</details>

<details>
<summary><b>Why not just freeze the whole account?</b></summary>

<br/>Because most of the money in a flagged account is often not stolen: salary, savings, a family member's transfer. India's MHA SOP of January 2026 asks banks to hold only the disputed amount, and High Courts have criticised blanket debit freezes on police requests. On the real data, a lien on the traced money releases 23% to 39% of what a whole-account freeze would lock.
</details>

<details>
<summary><b>Does the model decide who gets frozen?</b></summary>

<br/>No. The model only ranks and explains. An officer reviews each case, chooses a tracing rule and places any hold, and every action is recorded with the officer's name in the audit log.
</details>

<details>
<summary><b>How do you know the score isn't cheating?</b></summary>

<br/>Columns written after an investigation (freeze dates, flag date, alert reason) are removed. A strict fair-cutoff mode judges every account only on data from before its decision date (PR-AUC 0.724). Network signals are built out-of-fold, label-shuffle tests drop scores to the base rate, and experiments that did not help are reported too. See [Honesty checks](#honesty).
</details>

<details>
<summary><b>Is it fair to different customers?</b></summary>

<br/>Every run reports false alarms by gender, branch type, scheme and product, and the console has a Fairness page. Gender is never a model input; it is used only to check fairness. Name, phone and address are never used.
</details>

<details>
<summary><b>Do I need a powerful machine?</b></summary>

<br/>No. The full 400-million-row pipeline runs on an 8 GB laptop in about 20 to 45 minutes, using about 3 GB of RAM. The demo runs in about two minutes.
</details>

<details>
<summary><b>Could a bank actually use this?</b></summary>

<br/>It is a research and portfolio project, not a production system. The Scoring API shows how it would plug into core banking, and the hold rules cite their sources. Real use would need the bank's own data, model-risk review, a legal check of the rules, and human sign-off on every action.
</details>

<details>
<summary><b>What doesn't it do yet?</b></summary>

<br/>It does not read each transaction as a sequence (the likely reason the graph model scores higher), and it has no login or roles yet. CashOut Guard, which would spot mules about to withdraw the money, is planned. See [What's next](#next).
</details>

---

<a id="honesty"></a>

## Honesty checks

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

## Project structure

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

<a id="next"></a>

## What's next

- [x] Real-data pipeline that fits in 8 GB RAM
- [x] Involvement Score that beats the published tree-model benchmark
- [x] Officer console: queue, investigation, money trail, rings, PDF reports
- [x] Hold Calculator, Clock Engine and hash-chained audit log
- [x] Scoring API under 50 ms
- [x] One-command demo mode on invented data
- [x] Hosted public demo: [freezedesk.streamlit.app](https://freezedesk.streamlit.app/)
- [ ] CashOut Guard: spot accounts about to cash out, before the money leaves
- [ ] Transaction-sequence model to close the gap to the paper's graph model

---

<a id="data"></a>

## Data and responsible use

- **Dataset:** [RBIH NFPC Phase 2 on Kaggle](https://www.kaggle.com/datasets/abhyudayrbih/rbih-nfpc-phase-2), released by the Reserve Bank Innovation Hub. The data is **not** in this repository; download it yourself and follow its terms.
- Personal fields (name, phone, address) are never model inputs, and gender is used only to check fairness.
- The hold rules summarise the MHA SOP (January 2026) and court rulings as reported; check them with a legal team before any real use.
- This is a research and portfolio project, not a production fraud system. Real deployment needs bank data, model-risk review and human sign-off on every action.

---

## License

[MIT](LICENSE) © 2026 Akshat Kumar. The RBIH NFPC dataset has its own terms and is not covered by this license.

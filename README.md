# FreezeDesk

Fraud-ops workbench for Indian banks: detect money-mule accounts, hold only the
tainted amount, and release innocent customers on time.

This repo starts with the **Involvement Score model**, trained and tested on real
Indian bank data (RBIH NFPC, Kaggle).

## Plan
1. Data pipeline: load the 7 RBIH NFPC tables, join to labelled accounts.
2. Features: inflow/outflow speed, new-counterparty count, cash-out share,
   round amounts, account age, branch/PIN patterns.
3. Model 1: XGBoost / LightGBM + SHAP explanations.
4. Model 2: graph model (GraphSAGE) on the who-pays-whom network.
5. Evaluation: time-based split (train on older months, test on newer),
   PR-AUC, precision, recall, F1, false-alarm rate, innocent accounts held.
6. Optional generalisation tests: Elliptic2, IBM AML (synthetic).

Published baselines on this data (arXiv 2610.21314): XGBoost ROC-AUC 0.954 /
PR-AUC 0.732; HeteroGraphSAGE PR-AUC 0.815; RelGNN PR-AUC 0.860.

## Get the data
```bash
pip install -r requirements.txt
# put kaggle.json in ~/.kaggle/ (never commit it)
kaggle datasets download -d abhyudayrbih/rbih-nfpc-phase-2 -p data/raw --unzip
PYTHONPATH=src python -m freezedesk.inspect_data data/raw
```
Data files stay local and are git-ignored. Check the dataset's terms on Kaggle
before sharing anything derived from it.

## Layout
```
data/raw, data/processed   local only
src/freezedesk/            pipeline, features, models
notebooks/                 exploration
reports/                   metrics and charts
```

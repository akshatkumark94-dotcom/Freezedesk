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
kaggle datasets download -d abhyudayrbih/rbih-nfpc-phase-2 -p data/raw --unzip
python -m freezedesk.inspect_data data/raw      # with PYTHONPATH=src
```
Data files stay local and are git-ignored.

## Run the model
```bash
# Windows cmd: set PYTHONPATH=src     |  Mac/Linux: export PYTHONPATH=src
python -m freezedesk.build_features data/raw --memory 3GB   # add --extra for cash/balance/IP signals
python -m freezedesk.train data/raw
```
Outputs: `reports/metrics.json` (time split + random split, XGBoost vs LightGBM,
innocent accounts held, fairness by gender and rural branch),
`reports/shap_importance.csv`, `models/xgb_time_split.json`.

## Honest version (v2): leak check + fair cutoff + new signals
```bash
python -m freezedesk.leak_check data/raw
python -m freezedesk.build_features data/raw --cutoff --extra --out data/processed/features_v2.parquet
python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v2_noextra --drop-extra
python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v2
```
`--cutoff` describes every labelled account only with data from before a cutoff date
(mules: their flag date; others: a matched random flag date), so the model cannot
learn "this account went quiet after being frozen".

## Leakage and privacy rules
- Never used as features: `account_status`, `freeze_date`, `unfreeze_date`,
  `mule_flag_date`, `alert_reason`, `flagged_by_branch` (written after an investigation).
- Not used: name, phone, address. Gender is kept only for the fairness check.
- The alert threshold is chosen on validation data from the training set, not the test set.

## Layout
```
data/raw, data/processed   local only
src/freezedesk/            pipeline, features, models
notebooks/                 exploration
reports/                   metrics and charts
```

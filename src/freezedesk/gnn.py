"""Graph neural network on the account-counterparty network (pure PyTorch, CPU).

Why: the tree models see each account on its own, plus a few hand-made "guilt by
association" counts. The paper's best model (RelGNN, PR-AUC 0.860) learns straight
from the network. This model does the same with a simple, well-known design
(GraphSAGE-style message passing on a two-type graph):

    account --pays/receives--> counterparty <--pays/receives-- other accounts

Each layer: every counterparty averages what its accounts look like, then every
account averages what its counterparties look like, and mixes that with itself.
After two layers an account "sees" the accounts two steps away (its ring).

No label leaks:
  * inputs are the account features only (no labels, no association signals);
  * each fold trains on the labels of its training accounts only, and stops early
    on a validation slice of those same training accounts;
  * test-fold labels are only used to score the fold.
Folds are the same 5 folds as the tree models (same split, same seed), so the
scores can be compared and blended account by account.

Usage:
    python -m freezedesk.gnn data/raw --features data/processed/features_full.parquet --tag g1 --trees-tag v4

Needs PyTorch:  pip install torch   (or  pip install -e ".[gnn]")
"""
import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .train import PUBLISHED, SEED, load

REPORTS = Path("reports")
warnings.filterwarnings("ignore", message="Sparse (CSR tensor support|invariant checks)")
MAX_ONEHOT = 50          # one-hot a category only if it has this many levels or fewer


# ---------------------------------------------------------------- data

def node_features(feats: Path, drop=()):
    """All accounts (labelled and not) -> (aid array, float32 matrix, column names)."""
    f = pd.read_parquet(feats).drop(columns=[c for c in drop if c], errors="ignore")
    aid = f["account_id"].str.extract(r"(\d+)$")[0].astype("int64").to_numpy()
    cols = [c for c in f.columns if c != "account_id" and not c.startswith("_")]
    num, names = [], []
    for c in cols:
        s = f[c]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            x = s.astype("float64").to_numpy()
            miss = np.isnan(x)
            x = np.sign(x) * np.log1p(np.abs(x))             # tame heavy tails (amounts)
            mu, sd = np.nanmean(x) if (~miss).any() else 0.0, np.nanstd(x) if (~miss).any() else 1.0
            x = np.clip((x - mu) / (sd if sd > 0 else 1.0), -5, 5)
            num.append(np.nan_to_num(x, nan=0.0)); names.append(c)
            if miss.any():
                num.append(miss.astype("float64")); names.append(c + "_missing")
        else:
            s = s.astype("string").fillna("NA")
            if s.nunique() <= MAX_ONEHOT:
                d = pd.get_dummies(s, prefix=c, dtype="float64")
                num.extend(d[k].to_numpy() for k in d.columns); names.extend(d.columns)
    X = np.column_stack(num).astype("float32")
    return aid, X, names


def build_graph(pairs: Path, aid: np.ndarray, max_deg: int, memory="2GB"):
    """Account->counterparty incidence, counterparties shared by 2..max_deg accounts."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'")
    e = con.execute(f"""
        WITH p AS (SELECT DISTINCT aid, cp FROM read_parquet('{Path(pairs).as_posix()}')),
             d AS (SELECT cp, COUNT(*) AS deg FROM p GROUP BY cp HAVING COUNT(*) BETWEEN 2 AND {max_deg})
        SELECT p.aid, p.cp, d.deg FROM p JOIN d USING (cp)""").df()
    con.close()
    pos = pd.Series(np.arange(len(aid)), index=aid)
    e = e[e["aid"].isin(pos.index)]
    a = pos.loc[e["aid"].to_numpy()].to_numpy()
    cp_codes, cp_uniq = pd.factorize(e["cp"])
    n_a, n_c = len(aid), len(cp_uniq)
    deg_c = np.bincount(cp_codes, minlength=n_c).astype("float32")
    deg_a = np.bincount(a, minlength=n_a).astype("float32")
    idx = torch.tensor(np.vstack([cp_codes, a]), dtype=torch.long)
    # mean over accounts of each counterparty:  (n_c x n_a)
    A2C = torch.sparse_coo_tensor(idx, torch.tensor(1.0 / deg_c[cp_codes]), (n_c, n_a)).coalesce().to_sparse_csr()
    # mean over counterparties of each account: (n_a x n_c)
    C2A = torch.sparse_coo_tensor(idx.flip(0), torch.tensor(1.0 / np.maximum(deg_a[a], 1)),
                                  (n_a, n_c)).coalesce().to_sparse_csr()
    a_extra = torch.tensor(np.log1p(deg_a)[:, None] / np.log1p(max(deg_a.max(), 1)), dtype=torch.float32)
    print(f"  graph: {n_a:,} accounts, {n_c:,} shared counterparties, {len(a):,} links "
          f"({(deg_a > 0).mean():.0%} of accounts linked)", flush=True)
    return A2C, C2A, a_extra


# ---------------------------------------------------------------- model

class Block(nn.Module):
    """One round of account -> counterparty -> account message passing.

    Counterparties have no state of their own: each one is the average of its
    accounts' messages. This keeps memory small (there can be a million
    counterparties) while each account still sees every account it shares a
    counterparty with.
    """
    def __init__(self, h, dropout):
        super().__init__()
        self.msg = nn.Linear(h, h)              # what an account tells its counterparties
        self.self_ = nn.Linear(h, h)
        self.nbr = nn.Linear(h, h)
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)

    def forward(self, ha, A2C, C2A):
        z = F.relu(self.msg(ha))
        nb = torch.sparse.mm(C2A, torch.sparse.mm(A2C, z))     # average over the account's ring
        return ha + self.drop(F.relu(self.norm(self.self_(ha) + self.nbr(nb))))


class BipartiteSAGE(nn.Module):
    def __init__(self, d_in, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList(Block(hidden, dropout) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, X, A2C, C2A):
        ha = self.inp(X)
        for b in self.blocks:
            ha = b(ha, A2C, C2A)
        return self.out(ha).squeeze(-1)


def fit_fold(X, graph, tr, ytr, args, seed):
    """Train on node indices `tr` (labels ytr); early-stop on a slice of them. Returns scores for all nodes."""
    torch.manual_seed(seed); np.random.seed(seed)
    A2C, C2A = graph
    fit_i, val_i, y_fit, y_val = train_test_split(tr, ytr, test_size=0.15, stratify=ytr, random_state=seed)
    fit_t = torch.tensor(fit_i); yf = torch.tensor(y_fit, dtype=torch.float32)
    m = BipartiteSAGE(X.shape[1], args.hidden, args.layers, args.dropout)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pw = torch.tensor((1 - y_fit.mean()) / max(y_fit.mean(), 1e-6)) ** 0.5   # soften the class imbalance
    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        m.train(); opt.zero_grad()
        logit = m(X, A2C, C2A)[fit_t]
        loss = F.binary_cross_entropy_with_logits(logit, yf, pos_weight=pw)
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
        if ep % args.eval_every == 0 or ep == args.epochs - 1:
            m.eval()
            with torch.no_grad():
                pv = torch.sigmoid(m(X, A2C, C2A)).numpy()
            ap = average_precision_score(y_val, pv[val_i])
            if ap > best + 1e-4:
                best, bad = ap, 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += args.eval_every
                if bad >= args.patience:
                    break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(X, A2C, C2A)).numpy(), best, ep + 1


# ---------------------------------------------------------------- run

def scores(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, help="default: <features>_pairs.parquet")
    ap.add_argument("--tag", default="gnn")
    ap.add_argument("--trees-tag", help="blend with out-of-fold tree scores from this training run")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1, help="average this many training runs per fold")
    ap.add_argument("--max-deg", type=int, default=500,
                    help="ignore counterparties used by more accounts than this (merchants, utilities)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    ap.add_argument("--drop", default="", help="comma-separated feature columns to leave out")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    pairs = a.pairs or a.features.with_name(a.features.stem + "_pairs.parquet")
    drop = a.drop.split(",")
    t0 = time.time()

    print(f"Loading features from {a.features} ...", flush=True)
    aid, Xn, names = node_features(a.features, drop)
    A2C, C2A, a_extra = build_graph(pairs, aid, a.max_deg)
    X = torch.tensor(np.hstack([Xn, a_extra.numpy()]))
    print(f"  {X.shape[1]} input columns per account", flush=True)

    df = load(a.raw, a.features, drop)                 # labelled accounts, same order as train.py
    pos = pd.Series(np.arange(len(aid)), index=aid)
    node = pos.loc[df["aid"].to_numpy()].to_numpy()
    y = df["is_mule"].to_numpy().astype(int)

    oof = np.zeros(len(df)); fold_of = np.zeros(len(df), dtype=int)
    unl = np.setdiff1d(np.arange(len(aid)), node)
    unl_score = np.zeros(len(unl))
    rows = []
    splits = list(StratifiedKFold(a.folds, shuffle=True, random_state=SEED).split(df, df["is_mule"]))
    if a.trees_tag:   # reuse the tree run's own folds, so the blend compares like with like
        tf = pd.read_parquet(a.processed / f"oof_predictions_{a.trees_tag}.parquet", columns=["account_id", "fold"])
        fmap = df["account_id"].map(tf.set_index("account_id")["fold"])
        if fmap.notna().all():
            fv = fmap.to_numpy().astype(int)
            splits = [(np.where(fv != k)[0], np.where(fv == k)[0]) for k in sorted(set(fv))]
            print(f"  using the {len(splits)} folds of tree run '{a.trees_tag}'", flush=True)
        else:
            print(f"  WARNING: {fmap.isna().sum():,} accounts missing from tree run '{a.trees_tag}'; using fresh folds")
    a.folds = len(splits)
    for f, (tr, te) in enumerate(splits):
        ps = []
        for s in range(a.seeds):
            p, val_ap, eps = fit_fold(X, (A2C, C2A), node[tr], y[tr], a, SEED + 100 * f + s)
            ps.append(p)
        p = np.mean(ps, axis=0)
        oof[te] = p[node[te]]; fold_of[te] = f + 1
        unl_score += p[unl] / a.folds
        roc, pr = scores(y[te], oof[te])
        rows.append({"fold": f + 1, "roc_auc": roc, "pr_auc": pr})
        print(f"  fold {f + 1}/{a.folds}: GNN ROC-AUC {roc:.4f}  PR-AUC {pr:.4f}  "
              f"(validation PR-AUC {val_ap:.4f}, {eps} epochs, {time.time() - t0:.0f}s)", flush=True)

    sfx = f"_{a.tag}"
    out = pd.DataFrame({"account_id": df["account_id"].to_numpy(), "is_mule": y, "gnn": oof, "fold": fold_of})
    a.processed.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.processed / f"gnn_oof{sfx}.parquet", index=False)
    fid = pd.read_parquet(a.features, columns=["account_id"])["account_id"].to_numpy()
    pd.DataFrame({"account_id": fid[unl], "gnn": unl_score}).to_parquet(
        a.processed / f"gnn_scores{sfx}.parquet", index=False)

    t = pd.DataFrame(rows)
    report = {"gnn": {"roc_auc": {"mean": t.roc_auc.mean(), "std": t.roc_auc.std()},
                      "pr_auc": {"mean": t.pr_auc.mean(), "std": t.pr_auc.std()}},
              "per_fold": rows, "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}
    print(f"\n[{a.folds}-fold cross-validation]")
    print(f"  GNN alone                ROC-AUC {t.roc_auc.mean():.4f} ({t.roc_auc.std():.4f})  "
          f"PR-AUC {t.pr_auc.mean():.4f} ({t.pr_auc.std():.4f})")

    if a.trees_tag:
        tf = a.processed / f"oof_predictions_{a.trees_tag}.parquet"
        tr_oof = pd.read_parquet(tf)
        m = out.merge(tr_oof[["account_id", "ensemble", "fold"]].rename(columns={"fold": "tfold"}), on="account_id")
        same = (m["fold"] == m["tfold"]).mean()
        if len(m) < len(out) or same < 1:
            print(f"  WARNING: tree folds match on only {same:.1%} of {len(m):,} accounts; blend is less trustworthy")

        def per_fold(fn):
            r = np.array([scores(d.is_mule, fn(d)) for _, d in m.groupby("fold")])
            return {"roc_auc": {"mean": r[:, 0].mean(), "std": r[:, 0].std(ddof=1)},
                    "pr_auc": {"mean": r[:, 1].mean(), "std": r[:, 1].std(ddof=1)}}

        # rule fixed in advance: equal-weight rank average of the GNN and the tree ensemble
        report["trees"] = per_fold(lambda d: d["ensemble"].to_numpy())
        report["blend"] = per_fold(lambda d: (rankdata(d["gnn"]) + rankdata(d["ensemble"])) / 2)
        for k, lab in (("trees", f"Trees ({a.trees_tag})"), ("blend", "Blend: GNN + trees")):
            r = report[k]
            print(f"  {lab:<24} ROC-AUC {r['roc_auc']['mean']:.4f} ({r['roc_auc']['std']:.4f})  "
                  f"PR-AUC {r['pr_auc']['mean']:.4f} ({r['pr_auc']['std']:.4f})")
    for k, v in PUBLISHED.items():
        print(f"  {k:<28} ROC-AUC {v['roc_auc']:.4f}  PR-AUC {v['pr_auc']:.4f}")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"metrics_gnn{sfx}.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved {a.processed / f'gnn_oof{sfx}.parquet'} and {REPORTS / f'metrics_gnn{sfx}.json'}"
          f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

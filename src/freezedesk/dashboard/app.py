"""FreezeDesk dashboard (Streamlit). Run: python -m freezedesk.dashboard --tag v4_strict"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from freezedesk.dashboard.data import Store, friendly, tags

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9aa0a6"
PAPER = {"LightGBM": (0.9479, 0.7325, 0.6799), "XGBoost": (0.9541, 0.7324, None), "RelGNN (GNN)": (0.9848, 0.8598, 0.7930)}

st.set_page_config(page_title="FreezeDesk", page_icon="🛡️", layout="wide")

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=None)
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--processed", default="data/processed")
args, _ = ap.parse_known_args(sys.argv[1:])
RAW, PROC = Path(args.raw), Path(args.processed)


def fmt(v):
    if isinstance(v, (int, float, np.number)) and pd.notna(v):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.3g}"
    return str(v)


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.12, x=0), font=dict(size=13))
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    fig.update_xaxes(showgrid=False)
    return fig


@st.cache_resource(show_spinner="Loading results ...")
def get_store(tag):
    return Store(tag, RAW, PROC)


available = tags(PROC)
if not available:
    st.error(f"No results found in {PROC}. Run `python -m freezedesk.train ...` first.")
    st.stop()

with st.sidebar:
    st.markdown("## 🛡️ FreezeDesk")
    st.caption("Money-mule detection workbench")
    tag = st.selectbox("Model run", available,
                       index=available.index(args.tag) if args.tag in available else len(available) - 1)
    page = st.radio("Page", ["Overview", "Threshold explorer", "Why the model decides", "Fairness",
                             "Alert queue", "Account investigation"])
    S = get_store(tag)
    default_thr = float(S.metrics.get("final_threshold", 0.5))
    if "thr" not in st.session_state:
        st.session_state.thr = float(np.floor(default_thr * 100) / 100)
    st.session_state.thr = st.slider("Alert threshold", 0.01, 0.99, st.session_state.thr, 0.01,
                                     help="Accounts scoring above this are flagged for review.")
    st.caption(f"Model's recommended threshold: {default_thr:.2f}")
    st.divider()
    st.caption("All data stays on this computer. The model never freezes an account: an officer decides.")

THR = st.session_state.thr
y, p = S.oof["is_mule"].to_numpy(), S.oof["ensemble"].to_numpy()

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Overview")
    st.caption(f"Run **{tag}** · features: `{S.feat_path.name}` · "
               f"{len(S.oof):,} labelled accounts evaluated out-of-fold · {len(S.scores):,} accounts scored")
    cv = S.metrics["cross_validation"]["ensemble"]
    c = S.confusion(y, p, THR)
    k = st.columns(5)
    k[0].metric("Mules caught", f"{c['recall']:.0%}", help="Recall at the current threshold")
    k[1].metric("Flags that are real mules", f"{c['precision']:.0%}", help="Precision at the current threshold")
    k[2].metric("Innocent accounts flagged", f"{c['fp']:,}", help=f"out of {c['fp'] + c['tn']:,} innocent accounts")
    k[3].metric("False alarm rate", f"{c['false_alarm_rate']:.2%}")
    k[4].metric("Accounts in alert queue", f"{int((S.scores.score >= THR).sum()):,}")

    st.subheader("Compared with the published benchmark")
    rows = [("Paper: " + m, v[0], v[1]) for m, v in PAPER.items()]
    rows.insert(2, ("FreezeDesk (this run)", cv["roc_auc"]["mean"], cv["pr_auc"]["mean"]))
    b = pd.DataFrame(rows, columns=["model", "ROC-AUC", "PR-AUC"])
    colors = [BLUE, BLUE, ORANGE, GREY]
    fig = go.Figure()
    for metric, off in (("ROC-AUC", 0), ("PR-AUC", 1)):
        fig.add_trace(go.Bar(x=b["model"], y=b[metric], name=metric, marker_color=[BLUE, ORANGE][off],
                             text=b[metric].map("{:.3f}".format), textposition="outside"))
    fig.update_layout(barmode="group", yaxis_range=[0, 1.1])
    st.plotly_chart(style(fig), width="stretch")
    st.caption(f"FreezeDesk scores are 5-fold cross-validation means "
               f"(ROC-AUC ± {cv['roc_auc']['std']:.3f}, PR-AUC ± {cv['pr_auc']['std']:.3f}). "
               "Paper: arXiv 2610.21314, same RBIH NFPC dataset.")

    t = S.metrics.get("time_split", {}).get("ensemble")
    if t:
        st.subheader("Realistic test: train on older accounts, test on the newest 20%")
        k = st.columns(4)
        k[0].metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        k[1].metric("PR-AUC", f"{t['pr_auc']:.3f}")
        k[2].metric("Precision", f"{t['precision']:.0%}")
        k[3].metric("Top 1% of scores that are mules", f"{t['precision_top_1%']:.0%}")

# ------------------------------------------------------------------ Threshold explorer
elif page == "Threshold explorer":
    st.title("Threshold explorer")
    st.caption("Move the alert threshold in the sidebar. Lower catches more mules but flags more innocent people.")
    c = S.confusion(y, p, THR)
    a, b2 = st.columns([1, 1.4])
    with a:
        st.markdown(f"#### At threshold **{THR:.2f}**")
        box = pd.DataFrame({"Model says MULE": [c["tp"], c["fp"]], "Model says NORMAL": [c["fn"], c["tn"]]},
                           index=[f"Real mule ({c['tp'] + c['fn']:,})", f"Innocent ({c['fp'] + c['tn']:,})"])
        st.dataframe(box, width="stretch")
        st.markdown(f"- **{c['tp']:,}** mules caught, **{c['fn']:,}** missed\n"
                    f"- **{c['fp']:,}** innocent accounts flagged ({c['false_alarm_rate']:.2%})\n"
                    f"- Precision **{c['precision']:.0%}**, recall **{c['recall']:.0%}**")
    with b2:
        pr, rc, th = precision_recall_curve(y, p)
        fig = go.Figure(go.Scatter(x=rc, y=pr, mode="lines", line=dict(color=BLUE, width=2), name="all thresholds",
                                   hovertemplate="recall %{x:.2f}<br>precision %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[c["recall"]], y=[c["precision"]], mode="markers", name="current threshold",
                                 marker=dict(color=ORANGE, size=12, line=dict(color="white", width=2))))
        fig.update_layout(title="Precision vs recall", xaxis_title="Recall (mules caught)",
                          yaxis_title="Precision (flags correct)", xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        st.plotly_chart(style(fig), width="stretch")
    grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
    tbl = pd.DataFrame([{**{"threshold": t}, **{k: v for k, v in S.confusion(y, p, t).items()
                                                if k in ("tp", "fp", "precision", "recall")}} for t in grid])
    tbl.columns = ["Threshold", "Mules caught", "Innocent flagged", "Precision", "Recall"]
    st.markdown("#### Trade-off table")
    st.dataframe(tbl.style.format({"Threshold": "{:.2f}", "Precision": "{:.0%}", "Recall": "{:.0%}"}), width="stretch", hide_index=True)

# ------------------------------------------------------------------ Signals
elif page == "Why the model decides":
    st.title("Why the model decides")
    top = S.shap.head(20)[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=[friendly(i) for i in top.index], orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}<br>mean |SHAP| %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Top 20 signals (average impact on the score, SHAP)")
    st.plotly_chart(style(fig, 560), width="stretch")

    st.markdown("#### Compare mules and normal accounts on one signal")
    num = [c for c in S.shap.index if c in S.features and pd.api.types.is_numeric_dtype(S.features[c])]
    sig = st.selectbox("Signal", num, format_func=friendly)
    d = S.features[["account_id", sig]].merge(S.oof[["account_id", "is_mule"]], on="account_id")
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi = d[sig].quantile([0.01, 0.99])
    d = d[(d[sig] >= lo) & (d[sig] <= hi)]
    fig = go.Figure()
    for lbl, col, name in ((0, BLUE, "Normal"), (1, ORANGE, "Mule")):
        fig.add_trace(go.Histogram(x=d.loc[d.is_mule == lbl, sig], name=name, marker_color=col, opacity=0.75,
                                   histnorm="percent", nbinsx=40))
    fig.update_layout(barmode="overlay", xaxis_title=friendly(sig), yaxis_title="% of accounts")
    st.plotly_chart(style(fig), width="stretch")
    m = d.groupby("is_mule")[sig].median()
    st.caption(f"Median: normal {m.get(0, np.nan):,.3g} · mule {m.get(1, np.nan):,.3g} (1st-99th percentile shown)")

# ------------------------------------------------------------------ Fairness
elif page == "Fairness":
    st.title("Fairness")
    st.caption("A fair model should not wrongly flag one group much more than another. Gender is never a model input.")
    g = S.oof_with_groups()
    for col, label in (("_gender", "Gender"), ("rural_branch", "Branch type"), ("scheme_code", "Scheme"),
                       ("product_family", "Product family")):
        rows = []
        for val, d in g.groupby(col, observed=True):
            if len(d) < 200:
                continue
            c = S.confusion(d["is_mule"].to_numpy(), d["ensemble"].to_numpy(), THR)
            name = {"_gender": str(val), "rural_branch": "Rural" if val == 1 else "Urban / semi-urban"}.get(col, str(val))
            rows.append({"group": name, "accounts": len(d), "false alarm rate": c["false_alarm_rate"],
                         "mules caught": c["recall"]})
        if not rows:
            continue
        t = pd.DataFrame(rows)
        overall = S.confusion(y, p, THR)["false_alarm_rate"]
        worst = t["false alarm rate"].max()
        st.markdown(f"#### {label}")
        a, b2 = st.columns([1.3, 1])
        fig = go.Figure(go.Bar(x=t["group"], y=t["false alarm rate"] * 100, marker_color=BLUE,
                               text=(t["false alarm rate"] * 100).map("{:.2f}%".format), textposition="outside"))
        fig.add_hline(y=overall * 100, line_dash="dot", line_color=GREY, annotation_text="overall")
        fig.update_layout(yaxis_title="False alarm rate (%)")
        fig.update_yaxes(rangemode="tozero")
        a.plotly_chart(style(fig, 280), width="stretch")
        b2.dataframe(t.style.format({"false alarm rate": "{:.2%}", "mules caught": "{:.0%}", "accounts": "{:,}"}),
                     hide_index=True, width="stretch")
        if overall > 0 and worst > 1.5 * overall:
            b2.warning(f"⚠️ One group's false alarm rate is {worst / overall:.1f}x the overall rate.")
        else:
            b2.success("✓ No group is flagged more than 1.5x the overall rate.")

# ------------------------------------------------------------------ Alert queue
elif page == "Alert queue":
    st.title("Alert queue")
    st.caption("Highest-risk accounts first. Labelled accounts show honest out-of-fold scores.")
    q = S.scores.merge(S.features[["account_id", "account_age_days", "scheme_code", "_branch"]],
                       on="account_id", how="left")
    a, b2, c3 = st.columns(3)
    who = a.selectbox("Accounts", ["All", "Unlabelled only (new cases)", "Labelled only"])
    schemes = sorted(q["scheme_code"].dropna().astype(str).unique())
    pick = b2.multiselect("Scheme", schemes)
    n = c3.number_input("Show top", 10, 5000, 200, 10)
    q = q[q.score >= THR]
    if who.startswith("Unlabelled"):
        q = q[q.is_mule.isna()]
    elif who.startswith("Labelled"):
        q = q[q.is_mule.notna()]
    if pick:
        q = q[q.scheme_code.astype(str).isin(pick)]
    st.markdown(f"**{len(q):,}** accounts above threshold {THR:.2f}")
    show = q.head(int(n)).assign(**{
        "Top reasons": lambda d: d.reason_1.map(friendly) + " · " + d.reason_2.map(friendly) + " · " + d.reason_3.map(friendly),
        "Known label": lambda d: d.is_mule.map({1.0: "mule", 0.0: "normal"}).fillna("—")})
    view = show[["rank", "account_id", "score", "Top reasons", "account_age_days", "scheme_code", "_branch", "Known label"]]
    view.columns = ["Rank", "Account", "Score", "Top reasons", "Account age (days)", "Scheme", "Branch", "Known label"]
    st.dataframe(view.style.format({"Score": "{:.3f}", "Account age (days)": "{:,.0f}", "Branch": "{:.0f}"}).background_gradient(subset=["Score"], cmap="Oranges"),
                 hide_index=True, width="stretch", height=520)
    st.download_button("Download as CSV", view.to_csv(index=False).encode(), f"alert_queue_{tag}.csv", "text/csv")
    sel = st.selectbox("Open an account", view["Account"].head(200))
    if st.button("Investigate →"):
        st.session_state.account = sel
        st.info("Now open **Account investigation** in the sidebar.")

# ------------------------------------------------------------------ Account investigation
elif page == "Account investigation":
    st.title("Account investigation")
    acc = st.text_input("Account ID", st.session_state.get("account", S.scores.account_id.iloc[0]))
    row = S.scores[S.scores.account_id == acc]
    if row.empty:
        st.warning("Account not found.")
        st.stop()
    r = row.iloc[0]
    f = S.features[S.features.account_id == acc].iloc[0]
    k = st.columns(4)
    k[0].metric("Mule score", f"{r.score:.3f}")
    k[1].metric("Rank", f"#{int(r['rank']):,} of {len(S.scores):,}")
    k[2].metric("Status", "🚩 Flagged" if r.score >= THR else "Not flagged")
    k[3].metric("Known label", {1.0: "Mule", 0.0: "Normal"}.get(r.is_mule, "Unlabelled"))

    a, b2 = st.columns([1, 1])
    with a:
        st.markdown("#### Why this score")
        rs = pd.DataFrame({"signal": [friendly(r[f"reason_{i}"]) for i in (1, 2, 3)],
                           "impact": [r[f"reason_{i}_impact"] for i in (1, 2, 3)],
                           "value": [f.get(r[f"reason_{i}"]) for i in (1, 2, 3)]})
        fig = go.Figure(go.Bar(x=rs["impact"][::-1], y=rs["signal"][::-1], orientation="h", marker_color=ORANGE,
                               text=[f"value: {fmt(v)}" for v in rs["value"][::-1]], textposition="auto"))
        fig.update_layout(xaxis_title="Push towards 'mule' (SHAP)")
        st.plotly_chart(style(fig, 260), width="stretch")
    with b2:
        st.markdown("#### Profile")
        prof = {k2: f.get(k2) for k2 in ("account_age_days", "days_since_kyc", "scheme_code", "product_family",
                                         "regular_credit_share", "n_cp", "n_senders", "max_gap_days",
                                         "days_since_mobile_update", "out_in_ratio") if k2 in f}
        st.dataframe(pd.DataFrame({"Signal": [friendly(k2) for k2 in prof],
                                   "Value": [fmt(v) for v in prof.values()]}), hide_index=True, width="stretch")

    st.markdown("#### Money in and out over time")
    act = S.daily_activity(acc)
    if act.empty:
        st.caption("Transaction parts not found (run build_features first).")
    else:
        act["day"] = pd.to_datetime(act["day"])
        w = act.set_index("day")[["money_in", "money_out"]].resample("W").sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=w["day"], y=w["money_in"], name="Money in", marker_color=BLUE))
        fig.add_trace(go.Bar(x=w["day"], y=-w["money_out"], name="Money out", marker_color=ORANGE))
        fig.update_layout(barmode="relative", yaxis_title="Rs per week (out shown below zero)")
        st.plotly_chart(style(fig, 320), width="stretch")

    st.markdown("#### Who it deals with")
    cps = S.cp_summary(acc)
    if cps.empty:
        st.caption("Money network not found (needs the *_pairs.parquet file from build_features).")
    else:
        cps.columns = ["Counterparty", "Other accounts using it", "Known mules among them"]
        st.dataframe(cps, hide_index=True, width="stretch")
        if (cps["Known mules among them"] > 0).any():
            st.warning(f"⚠️ {int((cps['Known mules among them'] > 0).sum())} of these counterparties also deal with known mules.")

    st.markdown("#### Officer decision")
    st.caption("The model only recommends. Every decision is recorded with your note.")
    with st.form("decision"):
        officer = st.text_input("Officer")
        decision = st.radio("Decision", ["Review further", "Escalate", "No action"], horizontal=True)
        note = st.text_area("Reason / note")
        if st.form_submit_button("Record decision"):
            rec = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "account_id": acc,
                                 "score": round(float(r.score), 4), "officer": officer, "decision": decision,
                                 "note": note, "model_run": tag}])
            path = S.decisions_path()
            rec.to_csv(path, mode="a", header=not path.exists(), index=False)
            st.success("Decision recorded.")
    path = S.decisions_path()
    if path.exists():
        hist = pd.read_csv(path)
        hist = hist[hist.account_id == acc]
        if len(hist):
            st.dataframe(hist, hide_index=True, width="stretch")

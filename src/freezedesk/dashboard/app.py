"""FreezeDesk dashboard (Streamlit).

Run:  python -m freezedesk.dashboard.prepare --tag v4     (once per model run)
      python -m freezedesk.dashboard --tag v4
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.metrics import precision_recall_curve

from freezedesk.dashboard.data import Store, case_status, friendly, tags
from freezedesk.dashboard.report import case_report

# ---------------------------------------------------------------- look and feel
INK, MUTED, LINE, SURFACE = "#0f172a", "#64748b", "#e2e8f0", "#ffffff"
BLUE, TEAL, AMBER, RED, GREEN, SLATE = "#2563eb", "#0d9488", "#d97706", "#dc2626", "#16a34a", "#94a3b8"
BAND = {"High": (RED, "#fee2e2"), "Medium": (AMBER, "#fef3c7"), "Low": (GREEN, "#dcfce7")}
PAPER = {"LightGBM": (0.9479, 0.7325, 0.6799), "XGBoost": (0.9541, 0.7324, None), "RelGNN (GNN)": (0.9848, 0.8598, 0.7930)}

st.set_page_config(page_title="FreezeDesk", page_icon=":material/shield:", layout="wide")
st.logo(str(Path(__file__).with_name("logo.svg")), size="large")

pio.templates["fd"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BLUE, AMBER, TEAL, SLATE],
    xaxis=dict(showgrid=False, linecolor=LINE, ticks="", zeroline=False),
    yaxis=dict(gridcolor="#f1f5f9", zeroline=False, linecolor=LINE),
    legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK)),
    margin=dict(l=8, r=8, t=36, b=8)))
pio.templates.default = "fd"

st.markdown(f"""
<style>
  .block-container {{padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1400px;}}
  h1, h2, h3, h4 {{letter-spacing: -0.01em; color: {INK};}}
  [data-testid="stSidebar"] {{background: #0b1220;}}
  [data-testid="stSidebar"] * {{color: #e2e8f0 !important;}}
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{color: #94a3b8 !important;}}
  [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
  [data-testid="stSidebar"] [data-baseweb="select"] > div {{background:#1e293b !important; border-color:#334155 !important;}}
  [data-testid="stSidebar"] [data-testid="stSelectbox"] input {{background:transparent !important;
      color:#f8fafc !important; -webkit-text-fill-color:#f8fafc !important; opacity:1 !important;}}
  .fd-kv {{display:grid; grid-template-columns: 1fr auto; gap: 6px 14px; font-size:.9rem;}}
  .fd-kv div:nth-child(odd) {{color:{MUTED};}} .fd-kv div:nth-child(even) {{font-weight:600; text-align:right;}}
  [data-testid="stSidebarNav"] a[aria-current="page"] {{background: rgba(37,99,235,.25); border-radius: 8px;}}
  .fd-hero {{display:flex; justify-content:space-between; align-items:flex-end; margin-bottom: .6rem;}}
  .fd-hero h1 {{margin:0; padding:0; font-size: 1.9rem;}}
  .fd-hero p {{margin:.2rem 0 0; color:{MUTED};}}
  .fd-pill {{display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.78rem; font-weight:600;
            border:1px solid {LINE}; color:{MUTED}; background:#f8fafc; margin-left:.3rem;}}
  .fd-cards {{display:grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: .4rem 0 1rem;}}
  .fd-card {{background:{SURFACE}; border:1px solid {LINE}; border-radius:14px; padding:14px 16px;
            box-shadow: 0 1px 2px rgba(15,23,42,.04); border-top: 3px solid var(--accent);}}
  .fd-card .k {{font-size:.78rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.04em; font-weight:600;}}
  .fd-card .v {{font-size:1.65rem; font-weight:700; color:{INK}; margin-top:2px; line-height:1.2;}}
  .fd-card .s {{font-size:.8rem; color:{MUTED}; margin-top:2px;}}
  .fd-chip {{display:inline-block; padding:.2rem .7rem; border-radius:999px; font-weight:700; font-size:.85rem;}}
  .fd-reason {{border:1px solid {LINE}; border-left:4px solid {AMBER}; border-radius:10px; padding:10px 14px;
              margin-bottom:8px; background:#fffbeb33;}}
  .fd-reason b {{color:{INK};}} .fd-reason span {{color:{MUTED}; font-size:.85rem;}}
  [data-testid="stVerticalBlockBorderWrapper"] {{border-radius: 14px;}}
</style>""", unsafe_allow_html=True)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=None)
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--processed", default="data/processed")
args, _ = ap.parse_known_args(sys.argv[1:])
RAW, PROC = Path(args.raw), Path(args.processed)


# ---------------------------------------------------------------- helpers
def fmt(v):
    if isinstance(v, (int, float, np.number)) and pd.notna(v):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.3g}"
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def hero(title, sub, pills=()):
    p = "".join(f'<span class="fd-pill">{x}</span>' for x in pills)
    st.markdown(f'<div class="fd-hero"><div><h1>{title}</h1><p>{sub}</p></div><div>{p}</div></div>',
                unsafe_allow_html=True)


def cards(items):
    """items: (label, value, sub, accent colour)"""
    html = "".join(f'<div class="fd-card" style="--accent:{c}"><div class="k">{k}</div>'
                   f'<div class="v">{v}</div><div class="s">{s}</div></div>' for k, v, s, c in items)
    st.markdown(f'<div class="fd-cards">{html}</div>', unsafe_allow_html=True)


STATUS_COL = {"Open": (BLUE, "#dbeafe"), "In review": (AMBER, "#fef3c7"), "Escalated": (RED, "#fee2e2"),
              "Cleared": (GREEN, "#dcfce7")}


def status_chip(status):
    fg, bg = STATUS_COL.get(status, (MUTED, "#f1f5f9"))
    return f'<span class="fd-chip" style="color:{fg}; background:{bg}">{status}</span>'


def chip(band):
    fg, bg = BAND.get(band, (MUTED, "#f1f5f9"))
    return f'<span class="fd-chip" style="color:{fg}; background:{bg}">{band} risk</span>'


def chart(fig, h=340):
    fig.update_layout(height=h)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def band_of(score, thr):
    return "High" if score >= thr else ("Medium" if score >= thr * 0.5 else "Low")


@st.cache_resource(show_spinner="Loading results ...")
def get_store(tag):
    return Store(tag, RAW, PROC)


@st.cache_data(show_spinner=False, max_entries=64)
def cached(tag, kind, key):
    S = get_store(tag)
    if kind == "signal":
        return S.signal(key)
    if kind == "profile":
        return S.profile(key)
    if kind == "weekly":
        return S.weekly(key)
    if kind == "cps":
        return S.counterparties(key)
    if kind == "trail":
        return S.trail(key)
    raise ValueError(kind)


@st.cache_data(show_spinner=False)
def aid_labels(tag):
    q = get_store(tag).queue
    return dict(zip(q.account_id.str.extract(r"(\d+)$")[0].astype("int64"), q.account_id))


# ---------------------------------------------------------------- setup
available = tags(PROC)
if not available:
    st.error(f"No results found in `{PROC}`. Train a model first: `python -m freezedesk.train ...`")
    st.stop()

with st.sidebar:
    st.caption("Money-mule detection workbench")
    tag = st.selectbox("Model run", available,
                       index=available.index(args.tag) if args.tag in available else len(available) - 1)

if not Store.ready(PROC, tag):
    st.title("One quick setup step")
    st.info("The dashboard reads small precomputed tables so every page opens instantly. "
            "Build them once for this model run (takes a few minutes on the full dataset):")
    st.code(f"python -m freezedesk.dashboard.prepare --tag {tag}", language="bash")
    st.caption("Then refresh this page.")
    st.stop()

S = get_store(tag)
with st.sidebar:
    if "thr" not in st.session_state or st.session_state.get("thr_tag") != tag:
        st.session_state.thr = float(np.floor(S.threshold * 100) / 100)
        st.session_state.thr_tag = tag
    THR = st.slider("Alert threshold", 0.01, 0.99, key="thr", step=0.01,
                    help="Accounts scoring at or above this go to the alert queue.")
    st.caption(f"Recommended by the model: **{S.threshold:.2f}**")

y, p = S.oof["is_mule"].to_numpy(), S.oof["ensemble"].to_numpy()
Q = S.queue
Q_band = np.where(Q.score >= THR, "High", np.where(Q.score >= THR * 0.5, "Medium", "Low"))


# ================================================================= pages
def page_overview():
    cv = S.metrics["cross_validation"]["ensemble"]
    hero("Overview", f"{len(S.oof):,} labelled accounts checked out-of-fold · {len(Q):,} accounts scored",
         [f"run {tag}", S.feat_path.stem])
    c = S.confusion(y, p, THR)
    cards([
        ("ROC-AUC", f"{cv['roc_auc']['mean']:.3f}", f"± {cv['roc_auc']['std']:.3f} over 5 folds", BLUE),
        ("PR-AUC", f"{cv['pr_auc']['mean']:.3f}", f"paper LightGBM {PAPER['LightGBM'][1]:.3f}", BLUE),
        ("Mules caught", f"{c['recall']:.0%}", f"{c['tp']:,} of {c['tp'] + c['fn']:,}", TEAL),
        ("Flags that are mules", f"{c['precision']:.0%}", "precision at this threshold", TEAL),
        ("Innocent flagged", f"{c['fp']:,}", f"{c['false_alarm_rate']:.2%} of innocent accounts", AMBER),
        ("In alert queue", f"{int((Q.score >= THR).sum()):,}", "all scored accounts", RED),
    ])

    a, b = st.columns([1.25, 1], gap="large")
    with a, st.container(border=True):
        st.markdown("##### Against the published benchmark")
        rows = [("Paper · XGBoost", *PAPER["XGBoost"][:2], SLATE), ("Paper · LightGBM", *PAPER["LightGBM"][:2], SLATE),
                ("FreezeDesk", cv["roc_auc"]["mean"], cv["pr_auc"]["mean"], BLUE),
                ("Paper · RelGNN (graph)", *PAPER["RelGNN (GNN)"][:2], "#cbd5e1")]
        fig = go.Figure()
        for i, metric in enumerate(("ROC-AUC", "PR-AUC")):
            fig.add_trace(go.Bar(y=[r[0] for r in rows], x=[r[1 + i] for r in rows], orientation="h", name=metric,
                                 marker_color=[r[3] for r in rows], marker_pattern_shape="" if i == 0 else "/",
                                 text=[f"{r[1 + i]:.3f}" for r in rows], textposition="outside",
                                 hovertemplate="%{y}<br>" + metric + " %{x:.3f}<extra></extra>"))
        fig.update_layout(barmode="group", xaxis_range=[0, 1.12], yaxis_autorange="reversed", bargap=0.3,
                          legend=dict(y=1.12))
        chart(fig, 330)
        st.caption("Solid = ROC-AUC, striped = PR-AUC. Same RBIH NFPC dataset (arXiv 2610.21314). "
                   "The graph model (RelGNN) is the next target on the roadmap.")
    with b, st.container(border=True):
        st.markdown("##### How well scores separate mules")
        fig = go.Figure()
        for lbl, col, name in ((0, SLATE, "Normal"), (1, RED, "Mule")):
            fig.add_trace(go.Histogram(x=p[y == lbl], name=name, marker_color=col, opacity=0.8,
                                       histnorm="percent", xbins=dict(start=0, end=1, size=0.025)))
        fig.add_vline(x=THR, line_dash="dot", line_color=INK, annotation_text=f"threshold {THR:.2f}",
                      annotation_position="top")
        fig.update_layout(barmode="overlay", xaxis_title="Mule score", yaxis_title="% of group", yaxis_type="log")
        chart(fig, 330)
        st.caption("Each group adds up to 100%. Log scale so the small mule group stays visible.")

    t = S.metrics.get("time_split", {}).get("ensemble")
    if t:
        st.markdown("##### Realistic test: trained on older accounts, tested on the newest 20%")
        cards([("ROC-AUC", f"{t['roc_auc']:.3f}", "time split", SLATE),
               ("PR-AUC", f"{t['pr_auc']:.3f}", "time split", SLATE),
               ("Precision", f"{t['precision']:.0%}", "at the chosen threshold", SLATE),
               ("Top 1% that are mules", f"{t['precision_top_1%']:.0%}", "highest scores", SLATE)])

    bands = pd.Series(Q_band).value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
    st.markdown("##### All scored accounts by risk band")
    cards([(f"{b} risk", f"{n:,}", f"{n / len(Q):.1%} of accounts", BAND[b][0]) for b, n in bands.items()])


def page_threshold():
    hero("Threshold explorer", "Lower catches more mules but puts more innocent people in the queue.",
         [f"threshold {THR:.2f}"])
    c = S.confusion(y, p, THR)
    cards([("Mules caught", f"{c['tp']:,}", f"{c['recall']:.0%} recall", TEAL),
           ("Mules missed", f"{c['fn']:,}", "score below threshold", AMBER),
           ("Innocent flagged", f"{c['fp']:,}", f"{c['false_alarm_rate']:.2%} false alarm rate", RED),
           ("Innocent left alone", f"{c['tn']:,}", "correctly not flagged", GREEN)])
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    curve = pd.DataFrame([{"t": t, **S.confusion(y, p, t)} for t in grid])
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("##### Precision vs recall")
        pr, rc, _ = precision_recall_curve(y, p)
        fig = go.Figure(go.Scatter(x=rc, y=pr, mode="lines", line=dict(color=BLUE, width=2), name="all thresholds",
                                   hovertemplate="recall %{x:.2f}<br>precision %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[c["recall"]], y=[c["precision"]], mode="markers", name="current",
                                 marker=dict(color=RED, size=13, line=dict(color="white", width=2))))
        fig.update_layout(xaxis_title="Recall (mules caught)", yaxis_title="Precision (flags correct)",
                          xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        chart(fig)
    with b, st.container(border=True):
        st.markdown("##### What each threshold costs")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve.t, y=curve.tp, name="Mules caught", line=dict(color=TEAL, width=2),
                                 hovertemplate="threshold %{x:.2f}<br>%{y:,} mules caught<extra></extra>"))
        fig.add_trace(go.Scatter(x=curve.t, y=curve.fp, name="Innocent flagged", line=dict(color=RED, width=2),
                                 hovertemplate="threshold %{x:.2f}<br>%{y:,} innocent flagged<extra></extra>"))
        fig.add_vline(x=THR, line_dash="dot", line_color=INK)
        fig.update_layout(xaxis_title="Threshold", yaxis_title="Accounts")
        chart(fig)
    st.markdown("##### Trade-off table")
    tbl = curve[curve.t.isin(np.round(np.arange(0.05, 0.96, 0.05), 2))]
    st.dataframe(tbl[["t", "tp", "fp", "precision", "recall"]], hide_index=True, width="stretch",
                 column_config={
                     "t": st.column_config.NumberColumn("Threshold", format="%.2f"),
                     "tp": st.column_config.NumberColumn("Mules caught", format="localized"),
                     "fp": st.column_config.NumberColumn("Innocent flagged", format="localized"),
                     "precision": st.column_config.ProgressColumn("Precision", min_value=0, max_value=1, format="percent"),
                     "recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="percent")})


def page_signals():
    hero("Why the model decides", "Which signals move the score most, measured with SHAP on the time-split model.")
    a, b = st.columns([1.1, 1], gap="large")
    with a, st.container(border=True):
        st.markdown("##### Top 15 signals")
        top = S.shap.head(15)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[friendly(i) for i in top.index], orientation="h",
                               marker_color=BLUE, hovertemplate="%{y}<br>avg impact %{x:.3f}<extra></extra>"))
        fig.update_layout(xaxis_title="Average impact (mean |SHAP|)")
        chart(fig, 520)
    with b, st.container(border=True):
        st.markdown("##### Mules vs normal accounts on one signal")
        num = [c for c in S.shap.index[:40] if not c.startswith(("product_code", "scheme_code", "product_family"))]
        sig = st.selectbox("Signal", num, format_func=friendly, label_visibility="collapsed")
        d = cached(tag, "signal", sig)
        d = d[pd.to_numeric(d[sig], errors="coerce").notna()]
        d[sig] = d[sig].astype(float).replace([np.inf, -np.inf], np.nan)
        d = d.dropna()
        if d.empty:
            st.caption("No numeric values for this signal.")
            return
        lo, hi = d[sig].quantile([0.01, 0.99])
        d = d[(d[sig] >= lo) & (d[sig] <= hi)]
        fig = go.Figure()
        for lbl, col, name in ((0, SLATE, "Normal"), (1, RED, "Mule")):
            fig.add_trace(go.Histogram(x=d.loc[d.is_mule == lbl, sig], name=name, marker_color=col, opacity=0.75,
                                       histnorm="percent", nbinsx=40))
        fig.update_layout(barmode="overlay", xaxis_title=friendly(sig), yaxis_title="% of group")
        chart(fig, 400)
        m = d.groupby("is_mule")[sig].median()
        st.caption(f"Median: normal **{fmt(m.get(0, np.nan))}**, mule **{fmt(m.get(1, np.nan))}** "
                   "(1st to 99th percentile shown).")


def page_fairness():
    hero("Fairness", "A fair model should not wrongly flag one group much more than another. "
                     "Gender is never a model input.")
    overall = S.confusion(y, p, THR)["false_alarm_rate"]
    cols = st.columns(2, gap="large")
    for i, (col, label) in enumerate((("_gender", "Gender"), ("rural_branch", "Branch type"),
                                      ("scheme_code", "Government scheme"), ("product_family", "Product family"))):
        if col not in S.oof:
            continue
        rows = []
        for val, d in S.oof.groupby(col, observed=True):
            if len(d) < 200:
                continue
            c = S.confusion(d["is_mule"].to_numpy(), d["ensemble"].to_numpy(), THR)
            name = {"rural_branch": "Rural" if val == 1 else "Urban / semi-urban"}.get(col, str(val))
            rows.append({"group": name, "accounts": len(d), "far": c["false_alarm_rate"], "recall": c["recall"]})
        if not rows:
            continue
        t = pd.DataFrame(rows).sort_values("far", ascending=False)
        worst = t["far"].max()
        with cols[i % 2], st.container(border=True):
            st.markdown(f"##### {label}")
            flag = overall > 0 and worst > 1.5 * overall
            fig = go.Figure(go.Bar(x=t["group"], y=t["far"] * 100, marker_color=[RED if flag and v == worst else BLUE
                                                                                for v in t["far"]],
                                   text=(t["far"] * 100).map("{:.2f}%".format), textposition="outside",
                                   hovertemplate="%{x}<br>false alarm rate %{y:.2f}%<extra></extra>"))
            fig.add_hline(y=overall * 100, line_dash="dot", line_color=MUTED, annotation_text="overall",
                          annotation_position="top left")
            fig.update_layout(yaxis_title="False alarm rate (%)", showlegend=False)
            fig.update_yaxes(rangemode="tozero")
            chart(fig, 260)
            if flag:
                st.warning(f"One group is flagged {worst / overall:.1f}x the overall rate.", icon=":material/warning:")
            else:
                st.success("No group is flagged more than 1.5x the overall rate.", icon=":material/check_circle:")


def page_queue():
    hero("Alert queue", "Highest risk first. Pick a row to open the investigation.",
         [f"threshold {THR:.2f}"])
    a, s2, b, c3 = st.columns([1.1, 1.5, 1.2, 0.8])
    who = a.segmented_control("Accounts", ["All", "New cases", "Labelled"], default="All")
    want = s2.segmented_control("Case status", ["Open", "Escalated", "Cleared", "All"], default="Open",
                                help="Open = no decision yet, or marked 'review further'.")
    schemes = sorted(Q["scheme_code"].dropna().astype(str).unique())
    pick = b.multiselect("Scheme", schemes, placeholder="All schemes")
    n = c3.number_input("Show top", 10, 5000, 300, 50)
    cs = case_status(S.decisions_path())
    q = Q.assign(band=Q_band)
    q = q[q.score >= THR].merge(cs, on="account_id", how="left")
    q["status"] = q["status"].fillna("Open")
    all_q = q
    if want == "Open":
        q = q[q.status.isin(["Open", "In review"])]
    elif want in ("Escalated", "Cleared"):
        q = q[q.status == want]
    if who == "New cases":
        q = q[q.is_mule.isna()]
    elif who == "Labelled":
        q = q[q.is_mule.notna()]
    if pick:
        q = q[q.scheme_code.astype(str).isin(pick)]
    sc = all_q.status.value_counts()
    cards([("Open cases", f"{int(sc.get('Open', 0) + sc.get('In review', 0)):,}",
            f"{int(sc.get('In review', 0)):,} in review", BLUE),
           ("Escalated", f"{int(sc.get('Escalated', 0)):,}", "sent for action", RED),
           ("Cleared", f"{int(sc.get('Cleared', 0)):,}", "no action needed", GREEN),
           ("Mules among labelled flags", f"{all_q.is_mule.mean():.0%}" if all_q.is_mule.notna().any() else "—",
            "precision on known cases", TEAL)])
    show = q.head(int(n)).copy()
    show["reasons"] = show.reason_1.map(friendly) + " · " + show.reason_2.map(friendly)
    show["label"] = show.is_mule.map({1.0: "mule", 0.0: "normal"}).fillna("new")
    view = show[["rank", "account_id", "score", "status", "reasons", "account_age_days", "scheme_code", "label"]]
    ev = st.dataframe(view, hide_index=True, width="stretch", height=min(480, 38 + 35 * max(len(view), 1)),
                      on_select="rerun",
                      selection_mode="single-row", key="queue_table",
                      column_config={
                          "rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
                          "account_id": st.column_config.TextColumn("Account"),
                          "score": st.column_config.ProgressColumn("Mule score", min_value=0, max_value=1, format="%.3f"),
                          "status": st.column_config.TextColumn("Status", width="small"),
                          "reasons": st.column_config.TextColumn("Top reasons", width="large"),
                          "account_age_days": st.column_config.NumberColumn("Age (days)", format="localized"),
                          "scheme_code": st.column_config.TextColumn("Scheme"),
                          "label": st.column_config.TextColumn("Known label", width="small")})
    rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
    l, r = st.columns([1, 4])
    if rows:
        acc = view.iloc[rows[0]]["account_id"]
        if l.button(f"Investigate {acc}", type="primary", icon=":material/search:"):
            st.session_state.account = acc
            st.switch_page(PAGES["investigate"])
    else:
        l.button("Investigate", disabled=True, icon=":material/search:", help="Select a row first")
    r.download_button("Download CSV", view.to_csv(index=False).encode(), f"alert_queue_{tag}.csv", "text/csv",
                      icon=":material/download:")


def network_figure(acc, cps, ego, labels):
    """Account in the middle, its counterparties in a ring, other accounts that share them outside."""
    fig = go.Figure()
    n = len(cps)
    cp_pos = {cp: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i, cp in enumerate(cps.cp)}
    ex, ey = [], []
    acc_pts = []
    for cp, (x, y0) in cp_pos.items():
        ex += [0, x, None]; ey += [0, y0, None]
        others = ego[ego.cp == cp].reset_index(drop=True)
        base = math.atan2(y0, x)
        slot = 2 * math.pi / n * 0.8
        for j, o in others.iterrows():
            ang = base + (j - (len(others) - 1) / 2) * slot / max(len(others), 1)
            ox, oy = 2.0 * math.cos(ang), 2.0 * math.sin(ang)
            ex += [x, ox, None]; ey += [y0, oy, None]
            acc_pts.append((ox, oy, labels.get(o.aid, f"#{o.aid}"), o.is_mule))
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#cbd5e1", width=1), hoverinfo="skip",
                             showlegend=False))
    cpx = [v[0] for v in cp_pos.values()]; cpy = [v[1] for v in cp_pos.values()]
    hov = [f"Counterparty {cp}<br>{int(r.other_accounts):,} other accounts<br>{int(r.known_mules)} known mules"
           for cp, r in zip(cps.cp, cps.itertuples())]
    fig.add_trace(go.Scatter(x=cpx, y=cpy, mode="markers", name="Counterparty", hovertext=hov, hoverinfo="text",
                             marker=dict(symbol="diamond", size=13, color=[AMBER if m > 0 else SLATE
                                                                         for m in cps.known_mules],
                                         line=dict(color="white", width=2))))
    for lab, col, name in ((1, RED, "Known mule"), (0, TEAL, "Known normal"), (None, "#cbd5e1", "Unlabelled")):
        pts = [a for a in acc_pts if (pd.isna(a[3]) if lab is None else a[3] == lab)]
        if pts:
            fig.add_trace(go.Scatter(x=[a[0] for a in pts], y=[a[1] for a in pts], mode="markers", name=name,
                                     hovertext=[a[2] for a in pts], hoverinfo="text",
                                     marker=dict(size=10, color=col, line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", name="This account", text=[acc],
                             textposition="bottom center", hoverinfo="text", hovertext=[acc],
                             marker=dict(size=24, color=BLUE, line=dict(color="white", width=3))))
    fig.update_xaxes(visible=False, range=[-2.4, 2.4])
    fig.update_yaxes(visible=False, range=[-2.4, 2.4], scaleanchor="x")
    fig.update_layout(legend=dict(orientation="h", y=-0.02))
    return fig


def trail_figure(acc, edges, labels):
    """Layered drawing: this account | counterparties | accounts | counterparties | accounts."""
    a0 = f"A{Store.aid(acc)}"
    level = {a0: 0}
    mule = {}
    for e in edges.itertuples():
        level.setdefault(e.src, e.level - 1)
        level.setdefault(e.dst, e.level)
        if pd.notna(e.is_mule):
            mule[e.dst] = int(e.is_mule)
    cols = {}
    for n_, l in level.items():
        cols.setdefault(l, []).append(n_)
    pos = {}
    for l, ns in cols.items():
        ns.sort(key=lambda x: (-mule.get(x, -1), x))
        for i, n_ in enumerate(ns):
            pos[n_] = (l, (i - (len(ns) - 1) / 2) / max(len(ns), 1))
    ex, ey = [], []
    for e in edges.itertuples():
        (x0, y0), (x1, y1) = pos[e.src], pos[e.dst]
        ex += [x0, x1, None]; ey += [y0, y1, None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#cbd5e1", width=1), hoverinfo="skip",
                               showlegend=False))

    def name(n_):
        return f"Counterparty {n_[1:]}" if n_.startswith("C") else labels.get(int(n_[1:]), f"#{n_[1:]}")
    groups = [("Counterparty", lambda n_: n_.startswith("C"), AMBER, "diamond", 11),
              ("Known mule", lambda n_: n_.startswith("A") and mule.get(n_) == 1, RED, "circle", 11),
              ("Known normal", lambda n_: n_.startswith("A") and mule.get(n_) == 0 and n_ != a0, TEAL, "circle", 10),
              ("Unlabelled", lambda n_: n_.startswith("A") and n_ not in mule and n_ != a0, "#cbd5e1", "circle", 10)]
    for gname, test, col, sym, size in groups:
        ns = [n_ for n_ in pos if test(n_)]
        if ns:
            fig.add_trace(go.Scatter(x=[pos[n_][0] for n_ in ns], y=[pos[n_][1] for n_ in ns], mode="markers",
                                     name=gname, hovertext=[name(n_) for n_ in ns], hoverinfo="text",
                                     marker=dict(symbol=sym, size=size, color=col, line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="This account", hovertext=[acc], hoverinfo="text",
                             marker=dict(size=22, color=BLUE, line=dict(color="white", width=3))))
    fig.update_xaxes(tickvals=[0, 1, 2, 3, 4], ticktext=["This account", "Its counterparties", "Accounts 1 step out",
                                                        "Their counterparties", "Accounts 2 steps out"],
                     range=[-0.3, 4.3], showline=False)
    fig.update_yaxes(visible=False, range=[-0.55, 0.55])
    fig.update_layout(legend=dict(orientation="h", y=1.06))
    return fig


@st.cache_data(show_spinner=False)
def run_summary(processed, run_tags):
    rows, curves = [], {}
    for t in run_tags:
        sfx = f"_{t}" if t else ""
        try:
            m = json.loads((Path("reports") / f"metrics{sfx}.json").read_text())
            o = pd.read_parquet(Path(processed) / f"oof_predictions{sfx}.parquet", columns=["is_mule", "ensemble"])
        except (FileNotFoundError, KeyError):
            continue
        cv = m["cross_validation"]["ensemble"]
        ts = m.get("time_split", {}).get("ensemble", {})
        rows.append({"run": t, "features": Path(m["features"]).stem, "signals": m.get("n_features"),
                     "graph": "yes" if m.get("association") else "no",
                     "roc": cv["roc_auc"]["mean"], "roc_sd": cv["roc_auc"]["std"],
                     "pr": cv["pr_auc"]["mean"], "pr_sd": cv["pr_auc"]["std"],
                     "f1": cv.get("f1", {}).get("mean"), "prec": cv.get("precision", {}).get("mean"),
                     "rec": cv.get("recall", {}).get("mean"),
                     "held": cv.get("innocent_accounts_held", {}).get("mean"),
                     "ts_pr": ts.get("pr_auc"), "ts_prec": ts.get("precision")})
        pr, rc, _ = precision_recall_curve(o["is_mule"], o["ensemble"])
        step = max(len(pr) // 400, 1)
        curves[t] = (rc[::step], pr[::step])
    return pd.DataFrame(rows), curves


def page_compare():
    hero("Compare runs", "Every trained model run side by side, all measured the same way (5-fold cross-validation).")
    df, curves = run_summary(str(PROC), tuple(available))
    if df.empty:
        st.info("No runs with metrics found.")
        return
    best = df.loc[df.pr.idxmax()]
    lgb = PAPER["LightGBM"][1]
    cards([("Runs", f"{len(df)}", ", ".join(df.run), SLATE),
           ("Best PR-AUC", f"{best.pr:.3f}", f"run {best.run}", BLUE),
           ("vs paper LightGBM", f"{best.pr - lgb:+.3f}", f"paper {lgb:.3f}", GREEN if best.pr > lgb else AMBER),
           (("Ahead of graph model" if best.pr > PAPER["RelGNN (GNN)"][1] else "Gap to graph model"),
            f"{abs(PAPER['RelGNN (GNN)'][1] - best.pr):.3f}", "RelGNN PR-AUC 0.860", SLATE)])
    pal = [BLUE, AMBER, TEAL, "#7c3aed", "#db2777", SLATE]
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("##### PR-AUC by run (with spread across folds)")
        fig = go.Figure(go.Bar(x=df.run, y=df.pr, error_y=dict(type="data", array=df.pr_sd, color=MUTED),
                               marker_color=[pal[i % len(pal)] for i in range(len(df))],
                               text=df.pr.map("{:.3f}".format), textposition="outside",
                               hovertemplate="%{x}<br>PR-AUC %{y:.3f}<extra></extra>"))
        for nm, (_, prv, _) in PAPER.items():
            if nm != "XGBoost":
                fig.add_hline(y=prv, line_dash="dot", line_color=MUTED, annotation_text=f"paper {nm} {prv:.3f}",
                              annotation_position="top right")
        fig.update_layout(yaxis_range=[0, 1.1], yaxis_title="PR-AUC", showlegend=False)
        chart(fig)
    with b, st.container(border=True):
        st.markdown("##### Precision vs recall")
        fig = go.Figure()
        for i, (t, (rc, pr)) in enumerate(curves.items()):
            fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=t, line=dict(color=pal[i % len(pal)], width=2),
                                     hovertemplate=t + "<br>recall %{x:.2f}<br>precision %{y:.2f}<extra></extra>"))
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        chart(fig)
    st.markdown("##### Full comparison")
    pct = lambda c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.3f")  # noqa: E731
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "run": "Run", "features": "Feature set", "signals": "Signals", "graph": "Graph signals",
        "roc": pct("ROC-AUC"), "roc_sd": st.column_config.NumberColumn("± ROC", format="%.3f"),
        "pr": pct("PR-AUC"), "pr_sd": st.column_config.NumberColumn("± PR", format="%.3f"),
        "f1": pct("F1"), "prec": pct("Precision"), "rec": pct("Recall"),
        "held": st.column_config.NumberColumn("Innocent held / fold", format="%.0f"),
        "ts_pr": pct("Time-split PR-AUC"), "ts_prec": pct("Time-split precision")})
    st.caption("Higher PR-AUC is the main goal: it measures how well rare mules are found without flagging innocents.")


def reason_text(col, value, impact):
    v = fmt(value)
    return (f'<div class="fd-reason"><b>{friendly(col)}</b> is <b>{v}</b><br>'
            f'<span>raised the score by {impact:+.2f} (SHAP)</span></div>')


def page_investigate():
    default = st.session_state.get("account", Q.account_id.iloc[0])
    with st.container():
        l, r = st.columns([3, 1])
        acc = l.text_input("Account ID", default, placeholder="e.g. ACC000123").strip()
        nav = r.selectbox("or jump to a top alert", Q.account_id.head(50), index=None, placeholder="Top 50 alerts")
        if nav:
            acc = nav
    st.session_state.account = acc
    row = Q[Q.account_id == acc]
    if row.empty:
        st.warning("Account not found in this model run.")
        return
    r = row.iloc[0]
    band = band_of(r.score, THR)
    label = {1.0: "Known mule", 0.0: "Known normal"}.get(r.is_mule, "Unlabelled")
    cs = case_status(S.decisions_path())
    cs = cs[cs.account_id == acc]
    status = cs.status.iloc[0] if len(cs) else "Open"
    st.markdown(f'<div class="fd-hero"><div><h1>{acc}</h1><p>{label} · rank #{int(r["rank"]):,} of '
                f'{len(Q):,} · {r.get("scheme_code", "")} · branch {fmt(r.get("_branch"))}</p></div>'
                f'<div>{status_chip(status)} {chip(band)}</div></div>', unsafe_allow_html=True)
    if st.session_state.pop("recorded", None):
        st.toast("Decision recorded", icon=":material/check_circle:")
    f = cached(tag, "profile", acc)
    w = cached(tag, "weekly", acc)
    cps = cached(tag, "cps", acc)
    tr = cached(tag, "trail", acc)

    a, b, c = st.columns([1, 1.3, 1.2], gap="medium")
    with a, st.container(border=True, height=330):
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=float(r.score), number=dict(valueformat=".2f", font=dict(size=40)),
            gauge=dict(axis=dict(range=[0, 1], tickwidth=0), bar=dict(color=INK, thickness=0.25),
                       steps=[dict(range=[0, THR * 0.5], color=BAND["Low"][1]),
                              dict(range=[THR * 0.5, THR], color=BAND["Medium"][1]),
                              dict(range=[THR, 1], color=BAND["High"][1])],
                       threshold=dict(line=dict(color=RED, width=3), value=THR))))
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=0), title=dict(text="Mule score", x=0.5, xanchor="center"))
        chart(fig, 290)
    with b, st.container(border=True, height=330):
        st.markdown("##### Why this score")
        html = "".join(reason_text(r[f"reason_{i}"], f.get(r[f"reason_{i}"]), r[f"reason_{i}_impact"])
                       for i in (1, 2, 3) if pd.notna(r.get(f"reason_{i}")))
        st.markdown(html, unsafe_allow_html=True)
    with c, st.container(border=True, height=330):
        st.markdown("##### Profile")
        prof = [k for k in ("account_age_days", "days_since_kyc", "regular_credit_share", "n_cp", "n_senders",
                            "max_gap_days", "days_since_mobile_update", "out_in_ratio") if k in f]
        kv = "".join(f"<div>{friendly(k)}</div><div>{fmt(f.get(k))}</div>" for k in prof)
        st.markdown(f'<div class="fd-kv">{kv}</div>', unsafe_allow_html=True)

    left, right = st.columns([1.3, 1], gap="large")
    with left, st.container(border=True):
        st.markdown("##### Money in and out, per week")
        if w.empty:
            st.caption("No transaction history found for this account.")
        else:
            w["week"] = pd.to_datetime(w["week"])
            fig = go.Figure()
            fig.add_trace(go.Bar(x=w.week, y=w.money_in, name="Money in", marker_color=TEAL,
                                 hovertemplate="%{x|%d %b %Y}<br>in Rs %{y:,.0f}<extra></extra>"))
            fig.add_trace(go.Bar(x=w.week, y=-w.money_out, name="Money out", marker_color=AMBER,
                                 customdata=w.money_out,
                                 hovertemplate="%{x|%d %b %Y}<br>out Rs %{customdata:,.0f}<extra></extra>"))
            flag = f.get("_ref_date")
            if r.is_mule == 1 and pd.notna(flag):
                fig.add_vline(x=pd.to_datetime(flag), line_dash="dot", line_color=RED)
                fig.add_annotation(x=pd.to_datetime(flag), y=1, yref="paper", text="flagged", showarrow=False,
                                   font=dict(color=RED), yanchor="bottom")
            fig.update_layout(barmode="relative", bargap=0.15, yaxis_title="Rs (out shown below zero)")
            chart(fig, 380)
            cards([("Money in", f"Rs {w.money_in.sum():,.0f}", f"{len(w)} active weeks", TEAL),
                   ("Money out", f"Rs {w.money_out.sum():,.0f}",
                    f"{w.money_out.sum() / max(w.money_in.sum(), 1):.0%} of money in", AMBER),
                   ("Transactions", f"{int(w.n.sum()):,}", f"busiest week {int(w.n.max()):,}", SLATE)])
    with right, st.container(border=True):
        st.markdown("##### Money network")
        if cps.empty:
            st.caption("No shared counterparties found for this account.")
        else:
            top = cps.head(10)
            ego = S.ego_network(acc, top)
            labels = aid_labels(tag)
            chart(network_figure(acc, top, ego, labels), 380)
            risky = int((cps.known_mules > 0).sum())
            if risky:
                st.warning(f"{risky} of its counterparties also deal with known mules.", icon=":material/hub:")
            else:
                st.caption("None of its counterparties are shared with known mules.")

    with st.container(border=True):
        st.markdown("##### Money trail: two steps out")
        st.caption("Follows shared counterparties to other accounts, then their counterparties to a second ring. "
                   "Counterparties used by more than 500 accounts (big merchants, utilities) are skipped.")
        if tr["edges"].empty:
            st.caption("No shared counterparties to follow.")
        else:
            cards([("1 step out", f"{tr['hop1']:,}", "accounts sharing a counterparty", BLUE),
                   ("Known mules, 1 step", f"{tr['hop1_mules']:,}", "direct link", RED if tr["hop1_mules"] else SLATE),
                   ("2 steps out", f"{tr['hop2']:,}", "accounts in the explored part", BLUE),
                   ("Known mules, 2 steps", f"{tr['hop2_mules']:,}", "indirect link", AMBER if tr["hop2_mules"] else SLATE)])
            chart(trail_figure(acc, tr["edges"], aid_labels(tag)), 460)
            if len(tr["paths"]):
                lab = aid_labels(tag)
                pth = tr["paths"].assign(path=lambda d: [
                    f"{acc} → CP {r.cp1} → {lab.get(r.hop1_aid, r.hop1_aid)} → CP {r.cp2} → {lab.get(r.mule_aid, r.mule_aid)}"
                    for r in d.itertuples()])
                st.markdown("**Paths to known mules two steps away**")
                st.dataframe(pth[["path"]], hide_index=True, width="stretch",
                             column_config={"path": st.column_config.TextColumn("Path", width="large")})

    with st.expander("Counterparty table", icon=":material/table:"):
        if not cps.empty:
            st.dataframe(cps, hide_index=True, width="stretch", column_config={
                "cp": "Counterparty", "other_accounts": st.column_config.NumberColumn("Other accounts using it"),
                "known_mules": st.column_config.NumberColumn("Known mules among them")})

    with st.container(border=True):
        st.markdown("##### Officer decision")
        st.caption("The model only recommends. Every decision is stored with your note.")
        with st.form("decision", border=False):
            c1, c2 = st.columns([1, 2])
            officer = c1.text_input("Officer")
            decision = c2.segmented_control("Decision", ["Review further", "Escalate", "No action"],
                                            default="Review further")
            note = st.text_area("Reason / note", height=80)
            if st.form_submit_button("Record decision", type="primary", icon=":material/gavel:"):
                decision = decision or "Review further"
                rec = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "account_id": acc,
                                     "score": round(float(r.score), 4), "officer": officer, "decision": decision,
                                     "note": note, "model_run": tag}])
                path = S.decisions_path()
                rec.to_csv(path, mode="a", header=not path.exists(), index=False)
                st.session_state.recorded = True
                st.rerun()
        path = S.decisions_path()
        hist = pd.DataFrame()
        if path.exists():
            hist = pd.read_csv(path)
            hist = hist[hist.account_id == acc]
            if len(hist):
                st.dataframe(hist, hide_index=True, width="stretch")

    prof = [k for k in ("account_age_days", "days_since_kyc", "regular_credit_share", "n_cp", "n_senders",
                        "max_gap_days", "days_since_mobile_update", "out_in_ratio") if k in f]
    pdf = case_report(
        account_id=acc, run=tag, score=float(r.score), band=band, threshold=THR, rank=int(r["rank"]), total=len(Q),
        label=label, reasons=[(friendly(r[f"reason_{i}"]), fmt(f.get(r[f"reason_{i}"])), float(r[f"reason_{i}_impact"]))
                              for i in (1, 2, 3) if pd.notna(r.get(f"reason_{i}"))],
        profile=[(friendly(k), fmt(f.get(k))) for k in prof], weekly=w, counterparties=cps,
        trail=None if tr["edges"].empty else tr, decisions=hist)
    st.download_button("Download case report (PDF)", pdf, f"case_{acc}.pdf", "application/pdf",
                       type="primary", icon=":material/picture_as_pdf:")


PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
    "threshold": st.Page(page_threshold, title="Threshold explorer", icon=":material/tune:", url_path="threshold"),
    "signals": st.Page(page_signals, title="Why the model decides", icon=":material/insights:", url_path="signals"),
    "compare": st.Page(page_compare, title="Compare runs", icon=":material/compare_arrows:", url_path="compare"),
    "fairness": st.Page(page_fairness, title="Fairness", icon=":material/balance:", url_path="fairness"),
    "queue": st.Page(page_queue, title="Alert queue", icon=":material/notifications_active:", url_path="queue"),
    "investigate": st.Page(page_investigate, title="Account investigation", icon=":material/person_search:",
                           url_path="account"),
}
nav = st.navigation({"Model": [PAGES[k] for k in ("overview", "compare", "threshold", "signals", "fairness")],
                     "Operations": [PAGES["queue"], PAGES["investigate"]]})
with st.sidebar:
    st.divider()
    st.caption("All data stays on this computer. The model never freezes an account: an officer decides.")
nav.run()

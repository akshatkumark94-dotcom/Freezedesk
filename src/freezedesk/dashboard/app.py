"""FreezeDesk dashboard (Streamlit).

Run:  python -m freezedesk.dashboard.prepare --tag v4     (once per model run)
      python -m freezedesk.dashboard --tag v4 [--org "Bank name"]
"""
import argparse
import io
import json
import math
import sys
import zipfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.metrics import precision_recall_curve

from freezedesk import audit, clock, holds
from freezedesk.dashboard.data import Store, case_status, friendly, tags
from freezedesk.dashboard.report import case_report

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=None)
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--processed", default="data/processed")
ap.add_argument("--org", default="", help="Organisation name shown in the top bar")
args, _ = ap.parse_known_args(sys.argv[1:])
RAW, PROC = Path(args.raw), Path(args.processed)
AUDIT, HOLDS = audit.log_path(PROC), clock.holds_path(PROC)


# ---------------------------------------------------------------- look and feel (formal, banking)
NAVY, NAVY_D, NAVY_L = "#1F3A5F", "#15294A", "#E8EEF5"
INK, MUTED, LINE, SURFACE, BG = "#1B2430", "#5B6675", "#D9DEE5", "#FFFFFF", "#F4F6F9"
BLUE, TEAL, AMBER, RED, GREEN, SLATE = NAVY, "#4A7FA7", "#B7791F", "#B42318", "#2F7D4F", "#98A2B3"
HOLD_STATUS = {"Overdue": RED, "Breach": RED, "Due soon": AMBER, "Upcoming": NAVY, "Done": GREEN, "OK": GREEN,
               "Not applicable": SLATE}
BAND = {"High": (RED, "#FDECEA"), "Medium": (AMBER, "#FBF3E4"), "Low": (GREEN, "#EAF4EE")}
STATUS_COL = {"Open": (NAVY, NAVY_L), "In review": (AMBER, "#FBF3E4"), "Escalated": (RED, "#FDECEA"),
              "Cleared": (GREEN, "#EAF4EE")}
PAPER = {"LightGBM": (0.9479, 0.7325, 0.6799), "XGBoost": (0.9541, 0.7324, None), "RelGNN (GNN)": (0.9848, 0.8598, 0.7930)}
MAX_CASES = 6
HOVER = dict(bgcolor="white", bordercolor=NAVY, font=dict(size=12, color=INK, family="Segoe UI, Arial, sans-serif"),
             align="left")

st.set_page_config(page_title="FreezeDesk · Mule Risk Console", page_icon=":material/account_balance:", layout="wide")

pio.templates["fd"] = go.layout.Template(layout=dict(
    font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[NAVY, AMBER, TEAL, SLATE],
    xaxis=dict(showgrid=False, linecolor=LINE, ticks="", zeroline=False),
    yaxis=dict(gridcolor="#EDF0F4", zeroline=False, linecolor=LINE),
    legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
    hoverlabel=HOVER, margin=dict(l=8, r=8, t=32, b=8)))
pio.templates.default = "fd"

st.markdown(f"""
<style>
  [data-testid="stDecoration"] {{display:none;}}
  header[data-testid="stHeader"] {{background:{NAVY}; height:3.75rem;}}
  header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {{color:#fff !important; fill:#fff;}}
  .fd-topbar {{position:fixed; top:0; left:0; right:3.2rem; height:3.75rem; z-index:999991; background:{NAVY};
              color:#fff; display:flex; align-items:center; justify-content:space-between; padding:0 1.2rem;
              pointer-events:none; font-family:"Segoe UI", Arial, sans-serif;}}
  .fd-topbar .brand {{font-weight:700; font-size:1rem; letter-spacing:.03em; display:flex; align-items:center; gap:.55rem;}}
  .fd-topbar .brand span {{font-weight:400; opacity:.8; padding-left:.6rem; border-left:1px solid rgba(255,255,255,.35);}}
  .fd-topbar .meta {{font-size:.78rem; opacity:.9; letter-spacing:.02em;}}
  .fd-topbar .meta b {{font-weight:600;}}
  .block-container {{padding-top:4.3rem; padding-bottom:3rem; max-width:1440px;}}
  [data-testid="stSidebar"] {{background:#fff; border-right:1px solid {LINE};}}
  [data-testid="stSidebarHeader"] {{margin-top:3.2rem;}}
  [data-testid="stSidebarNav"] a {{border-radius:3px; padding-top:.2rem; padding-bottom:.2rem;}}
  [data-testid="stSidebarNav"] a span {{color:{INK};}}
  [data-testid="stSidebarNav"] a[aria-current="page"] {{background:{NAVY_L}; box-shadow: inset 3px 0 0 {NAVY};}}
  [data-testid="stSidebarNav"] a[aria-current="page"] span {{color:{NAVY}; font-weight:600;}}
  [data-testid="stNavSectionHeader"] {{text-transform:uppercase; font-size:.7rem !important; letter-spacing:.08em;
                                      color:{MUTED} !important; font-weight:600;}}
  h1, h2, h3, h4, h5 {{color:{INK}; letter-spacing:0;}}
  h5 {{font-size:.95rem !important; font-weight:600 !important; text-transform:uppercase; letter-spacing:.04em !important;
       color:{NAVY} !important;}}
  .fd-hero {{display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:.7rem;
            padding-bottom:.6rem; border-bottom:1px solid {LINE};}}
  .fd-hero .crumb {{font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:{MUTED}; font-weight:600;}}
  .fd-hero h1 {{margin:0; padding:0; font-size:1.55rem; font-weight:600;}}
  .fd-hero p {{margin:.15rem 0 0; color:{MUTED}; font-size:.9rem;}}
  .fd-tag {{display:inline-block; padding:.12rem .5rem; border-radius:3px; font-size:.72rem; font-weight:600;
           border:1px solid {LINE}; color:{MUTED}; background:#fff; margin-left:.3rem; letter-spacing:.03em;}}
  .fd-cards {{display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:10px; margin:.3rem 0 1rem;}}
  .fd-card {{background:{SURFACE}; border:1px solid {LINE}; border-radius:4px; padding:11px 14px;
            border-left:3px solid var(--accent);}}
  .fd-card .k {{font-size:.7rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.07em; font-weight:600;}}
  .fd-card .v {{font-size:1.4rem; font-weight:600; color:{INK}; margin-top:3px; line-height:1.2;
               font-variant-numeric: tabular-nums;}}
  .fd-card .s {{font-size:.76rem; color:{MUTED}; margin-top:2px;}}
  .fd-chip {{display:inline-block; padding:.18rem .55rem; border-radius:3px; font-weight:700; font-size:.72rem;
            text-transform:uppercase; letter-spacing:.06em; border:1px solid currentColor; margin-left:.3rem;}}
  .fd-reason {{border:1px solid {LINE}; border-left:3px solid {NAVY}; border-radius:3px; padding:8px 12px;
              margin-bottom:7px; background:#fff;}}
  .fd-reason b {{color:{INK};}} .fd-reason span {{color:{MUTED}; font-size:.82rem;}}
  .fd-kv {{display:grid; grid-template-columns:1fr auto; gap:6px 14px; font-size:.86rem;}}
  .fd-kv div:nth-child(odd) {{color:{MUTED};}} .fd-kv div:nth-child(even) {{font-weight:600; text-align:right;}}
  [data-testid="stVerticalBlockBorderWrapper"] {{border-radius:4px; background:#fff;}}
  .fd-foot {{font-size:.72rem; color:{MUTED};}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def fmt(v):
    if isinstance(v, (int, float, np.number)) and pd.notna(v):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.3g}"
    try:
        if v is None or pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    return str(v)


def rupees(v):
    """Indian style: 4.34 Cr, 12.5 L, or 45,000."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(v):
        return "—"
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:,.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:,.2f} L"
    return f"₹{v:,.0f}"


def hero(title, sub, pills=(), crumb="Model"):
    p = "".join(f'<span class="fd-tag">{x}</span>' for x in pills)
    c = f'<div class="crumb">{crumb}</div>' if crumb else ""
    st.markdown(f'<div class="fd-hero"><div>{c}<h1>{title}</h1><p>{sub}</p></div><div>{p}</div></div>',
                unsafe_allow_html=True)


def cards(items):
    """items: (label, value, sub, accent). Accent is a thin left rule; status colours only where they mean something."""
    html = "".join(f'<div class="fd-card" style="--accent:{c if c in (RED, AMBER, GREEN) else LINE}">'
                   f'<div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                   for k, v, s, c in items)
    st.markdown(f'<div class="fd-cards">{html}</div>', unsafe_allow_html=True)


def status_chip(status):
    fg, bg = STATUS_COL.get(status, (MUTED, "#F1F3F6"))
    return f'<span class="fd-chip" style="color:{fg}; background:{bg}">{status}</span>'


def chip(band):
    fg, bg = BAND.get(band, (MUTED, "#F1F3F6"))
    return f'<span class="fd-chip" style="color:{fg}; background:{bg}">{band} risk</span>'


def chart(fig, h=340):
    fig.update_layout(height=h)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def clickable_chart(fig, key, h):
    """Draw a network; return the account id of a clicked node (or None)."""
    fig.update_layout(height=h, clickmode="event+select", dragmode=False)
    ev = st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, on_select="rerun",
                         selection_mode="points", key=key)
    try:
        pts = ev.selection.points
    except AttributeError:
        pts = (ev or {}).get("selection", {}).get("points", [])
    for p in pts or []:
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)):
            cd = cd[0] if cd else None
        if isinstance(cd, str) and cd in QSET:
            return cd
    return None


def is_lab(m, lab):
    """Label test that is safe with missing values: lab None means 'unlabelled'."""
    return pd.isna(m) if lab is None else (not pd.isna(m) and int(m) == lab)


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



@st.cache_data(show_spinner=False, max_entries=256)
def hover_info(tag, accounts):
    S_ = get_store(tag)
    q = S_.queue[S_.queue.account_id.isin(accounts)]
    q = q[[c for c in ("account_id", "score", "is_mule", "scheme_code", "account_age_days") if c in q]]
    ni = S_.node_info(list(accounts)).drop(columns=["account_age_days"], errors="ignore")
    return q.merge(ni, on="account_id", how="left").set_index("account_id")


@st.cache_data(show_spinner=False, max_entries=64)
def cached_ring(tag, acc, max_deg, min_shared, limit):
    return get_store(tag).ring(acc, max_deg=max_deg, min_shared=min_shared, limit=limit)


# ---------------------------------------------------------------- setup
available = tags(PROC)
if not available:
    st.error(f"No results found in `{PROC}`. Train a model first: `python -m freezedesk.train ...`")
    st.stop()

with st.sidebar:
    st.markdown("<div class='fd-foot' style='text-transform:uppercase;letter-spacing:.08em;font-weight:600'>"
                "Session</div>", unsafe_allow_html=True)
    st.text_input("Officer name", value=st.session_state.get("officer", ""), key="officer_input",
                  placeholder="Required to record decisions",
                  on_change=lambda: st.session_state.update(officer=st.session_state.officer_input))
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

OFFICER = st.session_state.get("officer", "").strip()
st.markdown(f"""<div class="fd-topbar">
  <div class="brand"><svg width="18" height="20" viewBox="0 0 36 40"><path d="M18 2 L33 8 V19 C33 29 26 35 18 38
   C10 35 3 29 3 19 V8 Z" fill="none" stroke="#fff" stroke-width="3"/><path d="M11 20 L16 25 L25 15" stroke="#fff"
   stroke-width="3" fill="none"/></svg>FreezeDesk <span>Mule Risk Console</span></div>
  <div class="meta">{args.org or "Internal use only"} &nbsp;|&nbsp; Run <b>{tag}</b> &nbsp;|&nbsp; Threshold <b>{THR:.2f}</b>
   &nbsp;|&nbsp; Officer <b>{OFFICER or "not signed"}</b> &nbsp;|&nbsp; {datetime.now():%d %b %Y}</div>
</div>""", unsafe_allow_html=True)

y, p = S.oof["is_mule"].to_numpy(), S.oof["ensemble"].to_numpy()
Q = S.queue
QSET = set(Q.account_id)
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




# ================================================================= operations: shared pieces
def cases():
    return st.session_state.setdefault("cases", [])


def open_case(acc, switch=True):
    cs = cases()
    if acc not in cs:
        cs.append(acc)
        while len(cs) > MAX_CASES:
            cs.pop(0)
    st.session_state.active_case = acc
    if switch:
        st.switch_page(PAGES["investigate"])


def flash():
    msg = st.session_state.pop("flash", None)
    if msg:
        st.toast(msg, icon=":material/check_circle:")


def statuses():
    cs = case_status(S.decisions_path())
    return dict(zip(cs.account_id, cs.status))


def record(accounts, decision, note):
    path = S.decisions_path()
    sc = Q.set_index("account_id").score
    now = datetime.now().isoformat(timespec="seconds")
    rec = pd.DataFrame([{"time": now, "account_id": a, "score": round(float(sc.get(a, np.nan)), 4),
                         "officer": OFFICER, "decision": decision, "note": note, "model_run": tag} for a in accounts])
    rec.to_csv(path, mode="a", header=not path.exists(), index=False)
    for a in accounts:
        audit.append(AUDIT, OFFICER, "decision", a, {"decision": decision, "note": note, "model_run": tag,
                                                     "score": round(float(sc.get(a, np.nan)), 4)})


def hold_event(h, action, details=None):
    clock.save_hold(HOLDS, h)
    audit.append(AUDIT, OFFICER, action, h["account_id"], {"hold_id": h["hold_id"], **(details or {})})


def build_pdf(acc):
    r = Q[Q.account_id == acc].iloc[0]
    f = cached(tag, "profile", acc)
    band = band_of(r.score, THR)
    label = {1.0: "Known mule", 0.0: "Known normal"}.get(r.is_mule, "Unlabelled")
    prof = [k for k in ("account_age_days", "days_since_kyc", "regular_credit_share", "n_cp", "n_senders",
                        "max_gap_days", "days_since_mobile_update", "out_in_ratio") if k in f]
    tr = cached(tag, "trail", acc)
    path = S.decisions_path()
    hist = pd.read_csv(path) if path.exists() else pd.DataFrame()
    hist = hist[hist.account_id == acc] if len(hist) else hist
    return case_report(
        account_id=acc, run=tag, score=float(r.score), band=band, threshold=THR, rank=int(r["rank"]), total=len(Q),
        label=label, reasons=[(friendly(r[f"reason_{i}"]), fmt(f.get(r[f"reason_{i}"])), float(r[f"reason_{i}_impact"]))
                              for i in (1, 2, 3) if pd.notna(r.get(f"reason_{i}"))],
        profile=[(friendly(k), fmt(f.get(k))) for k in prof], weekly=cached(tag, "weekly", acc),
        counterparties=cached(tag, "cps", acc), trail=None if tr["edges"].empty else tr, decisions=hist)


def action_bar(selected, key, what="selected"):
    """Bulk decisions, open as cases, and PDFs for a list of accounts."""
    n = len(selected)
    with st.container(border=True):
        st.markdown(f"##### Actions on {n:,} {what} account{'s' if n != 1 else ''}")
        if not OFFICER:
            st.caption("Enter your officer name in the sidebar to record decisions.")
        c = st.columns([2.2, 1, 1, 1.2, 1.2, 1.2])
        note = c[0].text_input("Note", key=f"{key}_note", placeholder="Reason, recorded with each decision",
                               label_visibility="collapsed")
        off = n == 0 or not OFFICER
        for col, (lbl, dec, kind) in zip(c[1:4], (("Escalate", "Escalate", "primary"), ("Clear", "No action", "secondary"),
                                                    ("Keep in review", "Review further", "secondary"))):
            if col.button(lbl, key=f"{key}_{dec}", disabled=off, type=kind, width="stretch"):
                record(selected, dec, note or f"Bulk action ({n} accounts)")
                st.session_state.flash = f"{lbl}: {n} account{'s' if n != 1 else ''} recorded"
                st.rerun()
        if c[4].button("Open as cases", key=f"{key}_open", disabled=n == 0, width="stretch",
                       icon=":material/tab:", help=f"Opens up to {MAX_CASES} accounts as tabs"):
            for a in selected[:MAX_CASES]:
                open_case(a, switch=False)
            st.switch_page(PAGES["investigate"])
        zkey = f"{key}_zip"
        if c[5].button("Prepare PDFs", key=f"{key}_pdf", disabled=n == 0, width="stretch",
                       icon=":material/picture_as_pdf:", help="Case reports for up to 25 accounts, as one .zip"):
            buf = io.BytesIO()
            with st.spinner("Building case reports ..."), zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for a in selected[:25]:
                    z.writestr(f"case_{a}.pdf", build_pdf(a))
            st.session_state[zkey] = (tuple(selected[:25]), buf.getvalue())
        z = st.session_state.get(zkey)
        if z and z[0] == tuple(selected[:25]):
            st.download_button(f"Download {len(z[0])} case reports (.zip)", z[1], f"case_reports_{tag}.zip",
                               "application/zip", icon=":material/download:")


def card_text(acc, info, stat, extra=""):
    if acc not in info.index:
        return f"<b>{acc}</b>"
    r = info.loc[acc]
    lab = {1.0: "Known mule", 0.0: "Known normal"}.get(r.get("is_mule"), "Unlabelled")
    lines = [f"<b>{acc}</b>",
             f"Score <b>{r.score:.3f}</b>  ·  {band_of(r.score, THR)} risk",
             f"{lab}  ·  Case: {stat.get(acc, 'Open')}",
             f"Scheme {r.get('scheme_code', '—')}  ·  {fmt(r.get('account_age_days'))} days old"]
    if "in_amt" in r:
        lines.append(f"Money in {rupees(r.in_amt)}  ·  out {rupees(r.out_amt)}")
    if "n_cp" in r:
        lines.append(f"{fmt(r.n_cp)} counterparties in total")
    if extra:
        lines.append(extra)
    lines.append("<i>Click to open as a case</i>")
    return "<br>".join(lines)


# ================================================================= alert queue
def page_queue():
    flash()
    hero("Alert queue", "Highest risk first. Tick rows to act on several accounts at once.",
         [f"threshold {THR:.2f}"], crumb="Operations")
    a, s2, b, c3 = st.columns([1.1, 1.5, 1.2, 0.8])
    who = a.segmented_control("Accounts", ["All", "New cases", "Labelled"], default="All")
    want = s2.segmented_control("Case status", ["Open", "Escalated", "Cleared", "All"], default="Open",
                                help="Open = no decision yet, or kept in review.")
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
            f"{int(sc.get('In review', 0)):,} kept in review", NAVY),
           ("Escalated", f"{int(sc.get('Escalated', 0)):,}", "sent for action", RED),
           ("Cleared", f"{int(sc.get('Cleared', 0)):,}", "no action needed", GREEN),
           ("Mules among labelled flags", f"{all_q.is_mule.mean():.0%}" if all_q.is_mule.notna().any() else "—",
            "precision on known cases", SLATE)])
    show = q.head(int(n)).copy()
    show["reasons"] = show.reason_1.map(friendly) + " · " + show.reason_2.map(friendly)
    show["label"] = show.is_mule.map({1.0: "mule", 0.0: "normal"}).fillna("new")
    view = show[["rank", "account_id", "score", "band", "status", "reasons", "account_age_days", "scheme_code", "label"]]
    ev = st.dataframe(view, hide_index=True, width="stretch", height=min(460, 38 + 35 * max(len(view), 1)),
                      on_select="rerun", selection_mode="multi-row", key=f"queue_table_{want}_{who}",
                      column_config={
                          "rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
                          "account_id": st.column_config.TextColumn("Account"),
                          "score": st.column_config.ProgressColumn("Mule score", min_value=0, max_value=1, format="%.3f"),
                          "band": st.column_config.TextColumn("Risk", width="small"),
                          "status": st.column_config.TextColumn("Status", width="small"),
                          "reasons": st.column_config.TextColumn("Top reasons", width="large"),
                          "account_age_days": st.column_config.NumberColumn("Age (days)", format="localized"),
                          "scheme_code": st.column_config.TextColumn("Scheme"),
                          "label": st.column_config.TextColumn("Known label", width="small")})
    rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
    selected = list(view.iloc[rows]["account_id"]) if rows else []
    action_bar(selected, "queue")
    st.download_button("Export this view (CSV)", view.to_csv(index=False).encode(), f"alert_queue_{tag}.csv",
                       "text/csv", icon=":material/download:")


# ================================================================= network drawings
def network_figure(acc, cps, ego, labels, info, stat):
    """Account in the middle, its counterparties in a ring, other accounts that share them outside."""
    fig = go.Figure()
    n = len(cps)
    cp_pos = {cp: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i, cp in enumerate(cps.cp)}
    shared = ego.groupby("aid").cp.nunique().to_dict() if len(ego) else {}
    ex, ey, pts = [], [], []
    for cp, (x, y0) in cp_pos.items():
        ex += [0, x, None]; ey += [0, y0, None]
        others = ego[ego.cp == cp].reset_index(drop=True)
        base, slot = math.atan2(y0, x), 2 * math.pi / n * 0.8
        for j, o in others.iterrows():
            ang = base + (j - (len(others) - 1) / 2) * slot / max(len(others), 1)
            ox, oy = 2.0 * math.cos(ang), 2.0 * math.sin(ang)
            ex += [x, ox, None]; ey += [y0, oy, None]
            pts.append((ox, oy, labels.get(o.aid, f"#{o.aid}"), o.is_mule, shared.get(o.aid, 1)))
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#C9D1DB", width=1), hoverinfo="skip",
                             showlegend=False))
    hov = [f"<b>Counterparty {cp}</b><br>{int(r.other_accounts):,} other accounts use it"
           f"<br>{int(r.known_mules)} of them are known mules" for cp, r in zip(cps.cp, cps.itertuples())]
    fig.add_trace(go.Scatter(x=[v[0] for v in cp_pos.values()], y=[v[1] for v in cp_pos.values()], mode="markers",
                             name="Counterparty", hovertext=hov, hoverinfo="text",
                             marker=dict(symbol="diamond", size=12, color=[AMBER if m > 0 else SLATE for m in cps.known_mules],
                                         line=dict(color="white", width=1.5))))
    for lab, col, name in ((1, RED, "Known mule"), (0, TEAL, "Known normal"), (None, "#C3CAD4", "Unlabelled")):
        sel = [a for a in pts if is_lab(a[3], lab)]
        if sel:
            fig.add_trace(go.Scatter(
                x=[a[0] for a in sel], y=[a[1] for a in sel], mode="markers", name=name,
                customdata=[a[2] for a in sel], hoverinfo="text",
                hovertext=[card_text(a[2], info, stat, f"Shares <b>{a[4]}</b> counterpart{'y' if a[4] == 1 else 'ies'} "
                                                        "with this account") for a in sel],
                marker=dict(size=10, color=col, line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", name="This account", text=[acc],
                             textposition="bottom center", hoverinfo="text", hovertext=[card_text(acc, info, stat)],
                             marker=dict(size=22, color=NAVY, line=dict(color="white", width=3))))
    fig.update_xaxes(visible=False, range=[-2.4, 2.4])
    fig.update_yaxes(visible=False, range=[-2.4, 2.4], scaleanchor="x")
    fig.update_layout(legend=dict(orientation="h", y=-0.02), hoverlabel=HOVER)
    return fig


def trail_figure(acc, edges, labels, info, stat):
    """Layered drawing: this account | counterparties | accounts | counterparties | accounts."""
    a0 = f"A{Store.aid(acc)}"
    level, mule = {a0: 0}, {}
    for e in edges.itertuples():
        level.setdefault(e.src, e.level - 1)
        level.setdefault(e.dst, e.level)
        if pd.notna(e.is_mule):
            mule[e.dst] = int(e.is_mule)
    cols = {}
    for n_, lv in level.items():
        cols.setdefault(lv, []).append(n_)
    pos = {}
    for lv, ns in cols.items():
        ns.sort(key=lambda x: (-mule.get(x, -1), x))
        for i, n_ in enumerate(ns):
            pos[n_] = (lv, (i - (len(ns) - 1) / 2) / max(len(ns), 1))
    ex, ey = [], []
    for e in edges.itertuples():
        (x0, y0), (x1, y1) = pos[e.src], pos[e.dst]
        ex += [x0, x1, None]; ey += [y0, y1, None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#C9D1DB", width=1), hoverinfo="skip",
                               showlegend=False))
    deg = edges.groupby("src").size().to_dict()

    def acc_id(n_):
        return labels.get(int(n_[1:]), f"#{n_[1:]}")

    def hov(n_):
        if n_.startswith("C"):
            return f"<b>Counterparty {n_[1:]}</b><br>links {deg.get(n_, 0)} accounts shown here"
        step = {0: "this account", 2: "1 step out", 4: "2 steps out"}.get(pos[n_][0], "")
        return card_text(acc_id(n_), info, stat, f"Position: <b>{step}</b>")
    groups = [("Counterparty", lambda n_: n_.startswith("C"), AMBER, "diamond", 11),
              ("Known mule", lambda n_: n_.startswith("A") and mule.get(n_) == 1, RED, "circle", 11),
              ("Known normal", lambda n_: n_.startswith("A") and mule.get(n_) == 0 and n_ != a0, TEAL, "circle", 10),
              ("Unlabelled", lambda n_: n_.startswith("A") and n_ not in mule and n_ != a0, "#C3CAD4", "circle", 10)]
    for gname, test, col, sym, size in groups:
        ns = [n_ for n_ in pos if test(n_)]
        if ns:
            fig.add_trace(go.Scatter(
                x=[pos[n_][0] for n_ in ns], y=[pos[n_][1] for n_ in ns], mode="markers", name=gname,
                customdata=[acc_id(n_) if n_.startswith("A") else "" for n_ in ns],
                hovertext=[hov(n_) for n_ in ns], hoverinfo="text",
                marker=dict(symbol=sym, size=size, color=col, line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="This account", hoverinfo="text",
                             hovertext=[card_text(acc, info, stat)],
                             marker=dict(size=22, color=NAVY, line=dict(color="white", width=3))))
    fig.update_xaxes(tickvals=[0, 1, 2, 3, 4], ticktext=["This account", "Its counterparties", "Accounts 1 step out",
                                                        "Their counterparties", "Accounts 2 steps out"],
                     range=[-0.3, 4.3], showline=False)
    fig.update_yaxes(visible=False, range=[-0.55, 0.55])
    fig.update_layout(legend=dict(orientation="h", y=1.06), hoverlabel=HOVER)
    return fig


def ring_figure(seed, members, links, labels, info, stat):
    """Seed in the centre, ring members around it, shared counterparties between them."""
    accs = [labels.get(a, f"#{a}") for a in members.aid]
    n = max(len(accs), 1)
    pos = {seed: (0.0, 0.0)}
    for i, a in enumerate(accs):
        pos[a] = (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n))
    seed_aid = Store.aid(seed)
    l2 = links.assign(acc=[seed if a == seed_aid else labels.get(a, f"#{a}") for a in links.aid])
    l2 = l2[l2.acc.isin(pos)]
    top = l2.groupby("cp").acc.nunique().sort_values(ascending=False).head(24)
    # counterparties on an inner circle, ordered by the average direction of the members they tie together
    ang = {}
    for cp in top.index:
        mem = [m for m in l2[l2.cp == cp].acc if m != seed]
        ang[cp] = math.atan2(sum(pos[m][1] for m in mem), sum(pos[m][0] for m in mem)) if mem else 0.0
    order = sorted(top.index, key=lambda c_: ang[c_])
    cpos = {cp: (0.5 * math.cos(2 * math.pi * i / len(order) + 0.2), 0.5 * math.sin(2 * math.pi * i / len(order) + 0.2))
            for i, cp in enumerate(order)}
    ex, ey, cx, cy, ch = [], [], [], [], []
    for cp, k in top.items():
        mem = l2[l2.cp == cp].acc.tolist()
        mx, my = cpos[cp]
        cx.append(mx); cy.append(my)
        ch.append(f"<b>Counterparty {cp}</b><br>ties together {k} accounts in this ring")
        for m in mem:
            ex += [mx, pos[m][0], None]; ey += [my, pos[m][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#C9D1DB", width=1), hoverinfo="skip",
                               showlegend=False))
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", name="Shared counterparty", hovertext=ch, hoverinfo="text",
                             marker=dict(symbol="diamond", size=9, color=AMBER, line=dict(color="white", width=1))))
    shared = dict(zip(accs, members.shared))
    for lab, col, name in ((1, RED, "Known mule"), (0, TEAL, "Known normal"), (None, "#C3CAD4", "Unlabelled")):
        sel = [a for a, m in zip(accs, members.is_mule) if is_lab(m, lab)]
        if sel:
            fig.add_trace(go.Scatter(
                x=[pos[a][0] for a in sel], y=[pos[a][1] for a in sel], mode="markers", name=name, customdata=sel,
                hoverinfo="text", hovertext=[card_text(a, info, stat, f"Shares <b>{shared[a]}</b> small counterparties "
                                                                         "with the seed account") for a in sel],
                marker=dict(size=13, color=col, line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", name="Seed account", text=[seed], customdata=[seed],
                             textposition="bottom center", hoverinfo="text", hovertext=[card_text(seed, info, stat)],
                             marker=dict(size=24, color=NAVY, line=dict(color="white", width=3))))
    fig.update_xaxes(visible=False, range=[-1.35, 1.35])
    fig.update_yaxes(visible=False, range=[-1.35, 1.35], scaleanchor="x")
    fig.update_layout(legend=dict(orientation="h", y=-0.02), hoverlabel=HOVER)
    return fig


# ================================================================= ring investigation
def page_ring():
    flash()
    hero("Ring investigation", "Accounts tied to one another through several small shared counterparties. "
                               "Review and decide on the group together.", crumb="Operations")
    default = st.session_state.get("active_case") or Q.account_id.iloc[0]
    c = st.columns([1.6, 1, 1, 1])
    seed = c[0].text_input("Seed account", default).strip()
    max_deg = c[1].number_input("Small counterparty limit", 2, 500, 50, 5,
                                help="A counterparty counts as small if at most this many accounts use it. Bigger ones (merchants, utilities) are ignored.")
    min_shared = c[2].number_input("Min. shared counterparties", 1, 20, 2, 1,
                                   help="How many small counterparties an account must share with the seed.")
    limit = c[3].number_input("Max. ring size", 5, 80, 25, 5)
    if seed not in QSET:
        st.warning("Seed account not found in this model run.")
        return
    rg = cached_ring(tag, seed, int(max_deg), int(min_shared), int(limit))
    mem = rg["members"]
    if mem.empty:
        st.info("No accounts share enough small counterparties with this one. Try lowering the minimum shared, "
                "or raising the size limit for a small counterparty.")
        return
    labels = aid_labels(tag)
    stat = statuses()
    accs = [seed] + [labels.get(a, f"#{a}") for a in mem.aid]
    info = hover_info(tag, tuple(accs))
    tbl = pd.DataFrame({"account_id": accs, "shared": [None] + list(mem.shared)}).merge(
        info.reset_index(), on="account_id", how="left")
    tbl["status"] = tbl.account_id.map(stat).fillna("Open")
    tbl["band"] = [band_of(s, THR) if pd.notna(s) else "—" for s in tbl.score]
    tbl["label"] = tbl.is_mule.map({1.0: "mule", 0.0: "normal"}).fillna("new")
    cards([("Ring size", f"{len(tbl):,}", "seed + linked accounts", SLATE),
           ("Known mules", f"{int((tbl.is_mule == 1).sum()):,}", "already confirmed", RED),
           ("New high-risk", f"{int(((tbl.score >= THR) & tbl.is_mule.isna()).sum()):,}", "unlabelled, above threshold",
            AMBER),
           ("Open cases", f"{int(tbl.status.isin(['Open', 'In review']).sum()):,}", "no final decision", SLATE),
           ("Money in", rupees(tbl.get("in_amt", pd.Series(dtype=float)).sum()), "whole ring", SLATE),
           ("Money out", rupees(tbl.get("out_amt", pd.Series(dtype=float)).sum()), "whole ring", SLATE)])
    a, b = st.columns([1.1, 1], gap="medium")
    with a, st.container(border=True):
        st.markdown("##### Ring map")
        st.caption("Hover for account details. Click an account to open it as a case.")
        clicked = clickable_chart(ring_figure(seed, mem, rg["links"], labels, info, stat),
                                  f"ring_{seed}_{max_deg}_{min_shared}_{limit}", 520)
        if clicked:
            open_case(clicked)
    with b, st.container(border=True):
        st.markdown("##### Members")
        view = tbl[["account_id", "score", "band", "status", "shared", "label", "scheme_code"]]
        ev = st.dataframe(view, hide_index=True, width="stretch", height=470, on_select="rerun",
                          selection_mode="multi-row", key=f"ring_tbl_{seed}",
                          column_config={
                              "account_id": "Account",
                              "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f"),
                              "band": st.column_config.TextColumn("Risk", width="small"),
                              "status": st.column_config.TextColumn("Status", width="small"),
                              "shared": st.column_config.NumberColumn("Shared", help="Small counterparties shared with the seed"),
                              "label": st.column_config.TextColumn("Label", width="small"),
                              "scheme_code": "Scheme"})
        rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
    whole = st.toggle("Apply actions to the whole ring", value=not rows)
    selected = list(view.account_id) if whole else list(view.iloc[rows].account_id)
    action_bar(selected, f"ring_{seed}", "ring" if whole else "selected")


# ================================================================= account investigation (case tabs)
def reason_text(col, value, impact):
    return (f'<div class="fd-reason"><b>{friendly(col)}</b> is <b>{fmt(value)}</b><br>'
            f'<span>raised the score by {impact:+.2f} (SHAP)</span></div>')


def page_investigate():
    flash()
    hero("Account investigation", f"Open up to {MAX_CASES} accounts as cases and switch between them.",
         crumb="Operations")
    cs = cases()
    c1, c2, c3 = st.columns([1.6, 1.4, 1])
    with c1.form("open_case", border=False, clear_on_submit=True):
        i1, i2 = st.columns([3, 1], vertical_alignment="bottom")
        typed = i1.text_input("Open account", placeholder="Account ID, e.g. ACCT_000123")
        if i2.form_submit_button("Open", width="stretch", icon=":material/add:") and typed.strip():
            if typed.strip() in QSET:
                open_case(typed.strip(), switch=False)
                cs = cases()
            else:
                st.warning("Account not found in this model run.")
    pick = c2.selectbox("Or open a top alert", [a for a in Q.account_id.head(100) if a not in cs], index=None,
                        placeholder="Top 100 alerts not already open")
    if pick:
        open_case(pick, switch=False)
        st.rerun()
    if not cs:
        open_case(Q.account_id.iloc[0], switch=False)
        cs = cases()
    active = st.session_state.get("active_case")
    if active not in cs:
        active = cs[-1]
    sc = Q.set_index("account_id").score
    chosen = st.segmented_control("Open cases", cs, default=active, label_visibility="collapsed",
                                  format_func=lambda a: f"{a}  ·  {sc.get(a, float('nan')):.2f}")
    if chosen and chosen != active:
        st.session_state.active_case = active = chosen
    with c3:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("Close", width="stretch", icon=":material/close:", help="Close the case shown below"):
            cs.remove(active)
            st.session_state.active_case = cs[-1] if cs else None
            st.rerun()
        if b2.button("Close all", width="stretch"):
            cs.clear()
            st.session_state.active_case = None
            st.rerun()
    render_case(active)


def render_case(acc):
    r = Q[Q.account_id == acc].iloc[0]
    band = band_of(r.score, THR)
    label = {1.0: "Known mule", 0.0: "Known normal"}.get(r.is_mule, "Unlabelled")
    stat = statuses()
    status = stat.get(acc, "Open")
    st.markdown(f'<div class="fd-hero" style="margin-top:.4rem"><div><div class="crumb">Case</div><h1>{acc}</h1>'
                f'<p>{label} · rank #{int(r["rank"]):,} of {len(Q):,} · {r.get("scheme_code", "")} · branch '
                f'{fmt(r.get("_branch"))}</p></div><div>{status_chip(status)} {chip(band)}</div></div>',
                unsafe_allow_html=True)
    f = cached(tag, "profile", acc)
    w = cached(tag, "weekly", acc)
    cps = cached(tag, "cps", acc)
    tr = cached(tag, "trail", acc)
    labels = aid_labels(tag)

    a, b, c = st.columns([1, 1.3, 1.2], gap="medium")
    with a, st.container(border=True, height=330):
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=float(r.score), number=dict(valueformat=".2f", font=dict(size=38, color=INK)),
            gauge=dict(axis=dict(range=[0, 1], tickwidth=0), bar=dict(color=NAVY, thickness=0.25),
                       steps=[dict(range=[0, THR * 0.5], color=BAND["Low"][1]),
                              dict(range=[THR * 0.5, THR], color=BAND["Medium"][1]),
                              dict(range=[THR, 1], color=BAND["High"][1])],
                       threshold=dict(line=dict(color=RED, width=3), value=THR))))
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=0), title=dict(text="MULE SCORE", x=0.5, xanchor="center",
                                                                         font=dict(size=13, color=NAVY)))
        chart(fig, 290)
    with b, st.container(border=True, height=330):
        st.markdown("##### Why this score")
        st.markdown("".join(reason_text(r[f"reason_{i}"], f.get(r[f"reason_{i}"]), r[f"reason_{i}_impact"])
                            for i in (1, 2, 3) if pd.notna(r.get(f"reason_{i}"))), unsafe_allow_html=True)
    with c, st.container(border=True, height=330):
        st.markdown("##### Profile")
        prof = [k for k in ("account_age_days", "days_since_kyc", "regular_credit_share", "n_cp", "n_senders",
                            "max_gap_days", "days_since_mobile_update", "out_in_ratio") if k in f]
        kv = "".join(f"<div>{friendly(k)}</div><div>{fmt(f.get(k))}</div>" for k in prof)
        st.markdown(f'<div class="fd-kv">{kv}</div>', unsafe_allow_html=True)

    left, right = st.columns([1.3, 1], gap="medium")
    with left, st.container(border=True):
        st.markdown("##### Money in and out, per week")
        if w.empty:
            st.caption("No transaction history found for this account.")
        else:
            w = w.assign(week=pd.to_datetime(w["week"]))
            fig = go.Figure()
            fig.add_trace(go.Bar(x=w.week, y=w.money_in, name="Money in", marker_color=NAVY,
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
            cards([("Money in", rupees(w.money_in.sum()), f"{len(w)} active weeks", SLATE),
                   ("Money out", rupees(w.money_out.sum()),
                    f"{w.money_out.sum() / max(w.money_in.sum(), 1):.0%} of money in", SLATE),
                   ("Transactions", f"{int(w.n.sum()):,}", f"busiest week {int(w.n.max()):,}", SLATE)])
    with right, st.container(border=True):
        st.markdown("##### Direct money network")
        if cps.empty:
            st.caption("No shared counterparties found for this account.")
        else:
            top = cps.head(10)
            ego = S.ego_network(acc, top)
            ids = tuple(sorted({acc, *[labels.get(x, "") for x in ego.aid]} - {""}))
            st.caption("Hover a node for details. Click an account to open it as a new case.")
            clicked = clickable_chart(network_figure(acc, top, ego, labels, hover_info(tag, ids), stat),
                                      f"ego_{acc}", 380)
            if clicked and clicked != acc:
                open_case(clicked, switch=False)
                st.rerun()
            risky = int((cps.known_mules > 0).sum())
            if risky:
                st.warning(f"{risky} of its counterparties also deal with known mules.", icon=":material/hub:")

    with st.container(border=True):
        st.markdown("##### Money trail: two steps out")
        st.caption("Follows shared counterparties to other accounts, then their counterparties to a second ring. "
                   "Counterparties used by more than 500 accounts (big merchants, utilities) are skipped.")
        if tr["edges"].empty:
            st.caption("No shared counterparties to follow.")
        else:
            cards([("1 step out", f"{tr['hop1']:,}", "accounts sharing a counterparty", SLATE),
                   ("Known mules, 1 step", f"{tr['hop1_mules']:,}", "direct link", RED if tr["hop1_mules"] else SLATE),
                   ("2 steps out", f"{tr['hop2']:,}", "accounts in the explored part", SLATE),
                   ("Known mules, 2 steps", f"{tr['hop2_mules']:,}", "indirect link", AMBER if tr["hop2_mules"] else SLATE)])
            e = tr["edges"]
            ids = tuple(sorted({acc} | {labels.get(int(x[1:]), "") for x in pd.concat([e.src, e.dst]) if x.startswith("A")}
                               - {""}))
            clicked = clickable_chart(trail_figure(acc, e, labels, hover_info(tag, ids), stat), f"trail_{acc}", 460)
            if clicked and clicked != acc:
                open_case(clicked, switch=False)
                st.rerun()
            if len(tr["paths"]):
                pth = tr["paths"].assign(path=lambda d: [
                    f"{acc} → CP {x.cp1} → {labels.get(x.hop1_aid, x.hop1_aid)} → CP {x.cp2} → "
                    f"{labels.get(x.mule_aid, x.mule_aid)}" for x in d.itertuples()])
                st.markdown("**Paths to known mules two steps away**")
                st.dataframe(pth[["path"]], hide_index=True, width="stretch",
                             column_config={"path": st.column_config.TextColumn("Path", width="large")})
        if st.button("Investigate this account's ring", icon=":material/group_work:"):
            st.session_state.active_case = acc
            st.switch_page(PAGES["ring"])

    with st.expander("Counterparty table", icon=":material/table:"):
        if not cps.empty:
            st.dataframe(cps, hide_index=True, width="stretch", column_config={
                "cp": "Counterparty", "other_accounts": st.column_config.NumberColumn("Other accounts using it"),
                "known_mules": st.column_config.NumberColumn("Known mules among them")})

    hold_section(acc, r)

    with st.container(border=True):
        st.markdown("##### Officer decision")
        st.caption("The model only recommends. Every decision is stored with the officer's name and note.")
        if not OFFICER:
            st.info("Enter your officer name in the sidebar to record a decision.", icon=":material/badge:")
        with st.form(f"decision_{acc}", border=False):
            decision = st.segmented_control("Decision", ["Review further", "Escalate", "No action"],
                                            default="Review further")
            note = st.text_area("Reason / note", height=80)
            if st.form_submit_button("Record decision", type="primary", icon=":material/gavel:", disabled=not OFFICER):
                record([acc], decision or "Review further", note)
                st.session_state.flash = f"Decision recorded for {acc}"
                st.rerun()
        path = S.decisions_path()
        if path.exists():
            hist = pd.read_csv(path)
            hist = hist[hist.account_id == acc]
            if len(hist):
                st.dataframe(hist, hide_index=True, width="stretch")
    st.download_button("Download case report (PDF)", build_pdf(acc), f"case_{acc}.pdf", "application/pdf",
                       type="primary", icon=":material/picture_as_pdf:")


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


# ---------------------------------------------------------------- hold calculator, clock engine, audit log
def hold_section(acc, r):
    with st.container(border=True):
        st.markdown("##### Hold calculator: hold only the traced money")
        led = S.ledger(acc)
        if led.empty:
            st.caption("The full ledger is kept only for the top-scored accounts. To include more, run "
                       "`python -m freezedesk.dashboard.prepare --tag " + tag + " --ledger-top 10000`.")
            return
        own = 1 if r.is_mule == 1 else 0
        led = led.reset_index(drop=True)
        suggest = led.credit & ((led.cp_mules - own) >= 1)
        st.caption("Tick the disputed credits (from the victim's complaint). Ticked by default: money in from "
                   "counterparties that also deal with other known mules. The calculator then works out how much "
                   "of that money is still in the account, under four standard tracing rules.")
        cr = led[led.credit].assign(Disputed=suggest[led.credit])
        view = pd.DataFrame({"Disputed": cr.Disputed, "Date": pd.to_datetime(cr.ts), "Amount (Rs)": cr.amount,
                             "Counterparty": cr.cp.astype(str), "Channel": cr.channel,
                             "Known mules on counterparty": (cr.cp_mules - own).clip(lower=0).astype(int)},
                            index=cr.index)
        ed = st.data_editor(view, key=f"tx_{acc}", height=240, width="stretch", hide_index=True,
                            disabled=[c for c in view.columns if c != "Disputed"],
                            column_config={"Amount (Rs)": st.column_config.NumberColumn(format="%.2f"),
                                           "Date": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm")})
        mask = np.zeros(len(led), dtype=bool)
        mask[ed.index[ed.Disputed.to_numpy(dtype=bool)]] = True
        res = holds.calculate(led, mask)
        bal = res["balance"]
        cards([("Balance now", rupees(bal), "locked by a whole-account freeze", RED),
               ("Disputed credits", rupees(res["tainted_credits"]), f"{res['n_tainted_credits']} credits", AMBER)] +
              [(holds.METHOD_LABEL[m].split(" (")[0], rupees(res[m]),
                f"frees {rupees(max(bal - res[m], 0))} ({max(bal - res[m], 0) / bal:.0%})" if bal > 0 else "-", NAVY)
               for m in holds.METHODS])
        m_lbl = st.segmented_control("Tracing rule", [holds.METHOD_LABEL[m] for m in holds.METHODS],
                                     default=holds.METHOD_LABEL["victim_first"], key=f"meth_{acc}")
        method = {v: k for k, v in holds.METHOD_LABEL.items()}.get(m_lbl, "victim_first")
        pf = holds.path_frame(led, mask, method)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pf.ts, y=pf.balance, name="Balance", line=dict(color=SLATE, width=2, shape="hv"),
                                 hovertemplate="%{x|%d %b %Y %H:%M}<br>balance Rs %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=pf.ts, y=pf.tainted, name="Traced disputed money", fill="tozeroy",
                                 line=dict(color=RED, width=2, shape="hv"), fillcolor="rgba(180,35,24,0.12)",
                                 hovertemplate="%{x|%d %b %Y %H:%M}<br>traced Rs %{y:,.0f}<extra></extra>"))
        fig.update_layout(yaxis_title="Rs")
        chart(fig, 260)

        st.markdown("**Place a lien**")
        if not OFFICER:
            st.info("Enter your officer name in the sidebar to place a hold.", icon=":material/badge:")
        with st.form(f"hold_{acc}", border=False):
            c = st.columns([1.2, 1.2, 1, 1, 1])
            basis = c[0].selectbox("Basis", clock.BASES)
            ref = c[1].text_input("Reference (complaint / notice no.)")
            disputed = c[2].number_input("Disputed amount (Rs)", min_value=0.0,
                                         value=float(round(res["tainted_credits"], 2)), step=100.0)
            amount = c[3].number_input("Lien amount (Rs)", min_value=0.0, value=float(round(res[method], 2)),
                                       step=100.0, help="Defaults to the traced amount under the chosen rule")
            placed = c[4].date_input("Placed on", value=date.today())
            court = st.checkbox("Court (magistrate) order on file")
            if st.form_submit_button("Place lien", type="primary", icon=":material/lock:", disabled=not OFFICER):
                h = clock.new_hold(account_id=acc, basis=basis, reference=ref, method=method, amount=amount,
                                   disputed_amount=disputed, placed_at=placed.isoformat(), officer=OFFICER,
                                   court_order=court, court_order_at=placed.isoformat() if court else None)
                hold_event(h, "hold_placed", {"amount": amount, "disputed_amount": disputed, "basis": basis,
                                              "reference": ref, "method": method, "balance": bal})
                st.session_state.flash = f"Lien of {rupees(amount)} placed on {acc}"
                st.rerun()
        hs = clock.load_holds(HOLDS)
        hs = hs[hs.account_id == acc]
        if len(hs):
            sm = clock.summary(hs).merge(hs[["hold_id", "amount", "basis", "placed_at", "released_at"]], on="hold_id")
            st.dataframe(sm[["hold_id", "basis", "amount", "placed_at", "next_action", "status", "due", "released_at"]],
                         hide_index=True, width="stretch")
            st.page_link(PAGES["holds"], label="Manage holds and deadlines", icon=":material/schedule:")


def status_html(s):
    c = HOLD_STATUS.get(s, SLATE)
    return f'<span class="fd-chip" style="color:{c}">{s}</span>'


def deadline_html(d):
    when = f"Due {d['due']:%d %b %Y} ({d['days_left']} days) · " if d["due"] else ""
    kind = "Bank policy (editable)" if d["source_type"] == "bank_policy" else "Law / SOP"
    return (f'<div class="fd-reason"><b>{d["title"]}</b> {status_html(d["status"])}<br>'
            f'<span>{when}{kind}: {d["source"]}</span></div>')


def page_holds():
    st.markdown('<div class="fd-hero"><div><div class="crumb">Operations</div><h1>Holds and deadlines</h1>'
                '<p>Every lien with its legal and policy clocks, computed from the rules file.</p></div></div>',
                unsafe_allow_html=True)
    rules = clock.load_rules()
    c0, c1 = st.columns([1, 3])
    today = c0.date_input("As of", value=date.today(), help="Look ahead (or back) to see which deadlines fall due")
    c1.caption(rules["warning"])
    h = clock.load_holds(HOLDS)
    if h.empty:
        st.info("No holds yet. Open an account in Account investigation and use the Hold calculator to place a lien.",
                icon=":material/lock_open:")
        return
    sm = clock.summary(h, rules, today).merge(h, on="hold_id")
    open_ = sm[sm.released_at.isna()]
    cards([("Open holds", f"{len(open_):,}", f"{len(sm) - len(open_):,} released", NAVY),
           ("Money on hold", rupees(open_.amount.astype(float).sum()), "liens currently in force", NAVY),
           ("Overdue", f"{int((sm.status.isin(['Overdue', 'Breach'])).sum()):,}", "need action now", RED),
           ("Due soon", f"{int((sm.status == 'Due soon').sum()):,}",
            f"within {rules.get('due_soon_days', 3)} days", AMBER)])
    sm = sm.sort_values(["n_overdue", "days_left"], ascending=[False, True], na_position="last")
    ev = st.dataframe(sm[["hold_id", "account_id", "basis", "amount", "placed_at", "next_action", "status", "due",
                          "days_left", "released_at"]], hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="single-row", key="holds_tbl",
                      column_config={"hold_id": "Hold", "account_id": "Account", "basis": "Basis",
                                     "placed_at": "Placed", "status": "Status", "due": "Due",
                                     "released_at": "Released",
                                     "amount": st.column_config.NumberColumn("Lien (Rs)", format="%.0f"),
                                     "days_left": st.column_config.NumberColumn("Days left"),
                                     "next_action": st.column_config.TextColumn("Next action", width="large")})
    rows = ev.selection.rows if ev and ev.selection else []
    if not rows:
        st.caption("Select a hold to see all its deadlines and record actions.")
        return
    hold = h[h.hold_id == sm.iloc[rows[0]].hold_id].iloc[0].to_dict()
    with st.container(border=True):
        st.markdown(f"##### Hold {hold['hold_id']} on {hold['account_id']}")
        ds = clock.deadlines(hold, rules, today)
        st.markdown("".join(deadline_html(d) for d in ds), unsafe_allow_html=True)
        if not OFFICER:
            st.info("Enter your officer name in the sidebar to record actions.", icon=":material/badge:")
            return
        if pd.notna(hold.get("released_at")):
            st.caption(f"Released on {hold['released_at']}: {hold.get('release_reason') or ''}")
            return
        c = st.columns([1, 2, 1])
        when = c[0].date_input("Date of action", value=today, key="act_date")
        note = c[1].text_input("Note", key="act_note")
        acts = {"Customer notified": ("customer_notified_at", "customer_notified"),
                "Grievance received": ("grievance_at", "grievance_received"),
                "Grievance answered": ("grievance_answered_at", "grievance_answered"),
                "Court order on file": ("court_order_at", "court_order_recorded"),
                "Review done": ("last_review_at", "hold_reviewed")}
        b = st.columns(len(acts) + 1)
        for col, (lbl, (field, action)) in zip(b, acts.items()):
            if col.button(lbl, width="stretch", key=f"act_{field}"):
                hold[field] = when.isoformat()
                if field == "court_order_at":
                    hold["court_order"] = True
                hold_event(hold, action, {"date": when.isoformat(), "note": note})
                st.session_state.flash = f"{lbl}: recorded for {hold['hold_id']}"
                st.rerun()
        if b[-1].button("Release hold", type="primary", width="stretch", key="act_release"):
            hold["released_at"], hold["release_reason"] = when.isoformat(), note or "Released by officer"
            hold_event(hold, "hold_released", {"date": when.isoformat(), "note": note, "amount": hold["amount"]})
            st.session_state.flash = f"Hold {hold['hold_id']} released"
            st.rerun()


def page_audit():
    st.markdown('<div class="fd-hero"><div><div class="crumb">Operations</div><h1>Audit log</h1>'
                '<p>Every officer action, in order. Each entry is chained to the one before it by a SHA-256 hash, '
                'so any later edit or deletion is detected.</p></div></div>', unsafe_allow_html=True)
    v = audit.verify(AUDIT)
    if v["ok"]:
        st.success(f"Chain intact: {v['entries']:,} entries verified." +
                   (f" Latest hash `{v['head'][:16]}…`" if v.get("head") else ""), icon=":material/verified:")
    else:
        st.error(f"Tampering detected at entry {v['broken_at']}: {v['reason']}", icon=":material/gpp_bad:")
    t = audit.read(AUDIT)
    if t.empty:
        st.info("No actions recorded yet.")
        return
    c = st.columns(3)
    acc = c[0].text_input("Account", placeholder="e.g. ACCT_000123")
    off = c[1].multiselect("Officer", sorted(t.officer.dropna().unique()))
    act = c[2].multiselect("Action", sorted(t.action.unique()))
    if acc:
        t = t[t.account_id.fillna("").str.contains(acc.strip(), case=False)]
    if off:
        t = t[t.officer.isin(off)]
    if act:
        t = t[t.action.isin(act)]
    show = t.assign(details=t.details.map(lambda d: json.dumps(d, ensure_ascii=False)), hash=t.hash.str[:12])
    st.dataframe(show[["seq", "time", "officer", "action", "account_id", "details", "hash"]].iloc[::-1],
                 hide_index=True, width="stretch", height=min(560, 40 + 35 * len(show)),
                 column_config={"details": st.column_config.TextColumn("Details", width="large")})
    st.download_button("Export (.csv)", show.to_csv(index=False).encode(), "audit_log.csv", "text/csv",
                       icon=":material/download:")
    st.caption("To make tampering by someone with file access visible too, send the latest hash "
               "(`python -m freezedesk.audit head`) to a place officers cannot write, e.g. a daily email to compliance.")


PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
    "compare": st.Page(page_compare, title="Compare runs", icon=":material/compare_arrows:", url_path="compare"),
    "threshold": st.Page(page_threshold, title="Threshold explorer", icon=":material/tune:", url_path="threshold"),
    "signals": st.Page(page_signals, title="Why the model decides", icon=":material/insights:", url_path="signals"),
    "fairness": st.Page(page_fairness, title="Fairness", icon=":material/balance:", url_path="fairness"),
    "queue": st.Page(page_queue, title="Alert queue", icon=":material/notifications_active:", url_path="queue"),
    "investigate": st.Page(page_investigate, title="Account investigation", icon=":material/person_search:",
                           url_path="account"),
    "ring": st.Page(page_ring, title="Ring investigation", icon=":material/group_work:", url_path="ring"),
    "holds": st.Page(page_holds, title="Holds and deadlines", icon=":material/schedule:", url_path="holds"),
    "audit": st.Page(page_audit, title="Audit log", icon=":material/history_edu:", url_path="audit"),
}
nav = st.navigation({"Model": [PAGES[k] for k in ("overview", "compare", "threshold", "signals", "fairness")],
                     "Operations": [PAGES[k] for k in ("queue", "investigate", "ring", "holds", "audit")]})
with st.sidebar:
    st.divider()
    st.caption("All data stays on this computer. The model only recommends: every hold or freeze is decided "
               "and recorded by an authorised officer.")
nav.run()

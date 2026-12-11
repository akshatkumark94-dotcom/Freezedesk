"""One-page PDF case report for an account, built with ReportLab (no browser needed)."""
from datetime import datetime
from io import BytesIO

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK, MUTED, LINE = colors.HexColor("#0f172a"), colors.HexColor("#64748b"), colors.HexColor("#e2e8f0")
BAND = {"High": colors.HexColor("#dc2626"), "Medium": colors.HexColor("#d97706"), "Low": colors.HexColor("#16a34a")}


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("TEXTCOLOR", (0, 0), (-1, -1), INK),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9"))]
    t.setStyle(TableStyle(style))
    return t


def _flow_chart(weekly: pd.DataFrame, width=170 * mm, height=42 * mm):
    d = Drawing(width, height)
    w = weekly.tail(52)
    if w.empty:
        d.add(String(0, height / 2, "No transaction history.", fontSize=8, fillColor=MUTED))
        return d
    ch = VerticalBarChart()
    ch.x, ch.y, ch.width, ch.height = 30, 14, width - 40, height - 22
    ch.data = [list(w.money_in.astype(float)), list(-w.money_out.astype(float))]
    ch.groupSpacing, ch.barSpacing = 0.5, 0
    ch.categoryAxis.style = "stacked"
    ch.categoryAxis.categoryNames = [pd.Timestamp(x).strftime("%b %y") if i % 8 == 0 else ""
                                     for i, x in enumerate(w.week)]
    ch.categoryAxis.labels.fontSize = 6
    ch.categoryAxis.joinAxisMode = "bottom"
    ch.categoryAxis.labels.fontName = ch.valueAxis.labels.fontName = "Helvetica"
    ch.categoryAxis.visibleTicks = 0
    ch.valueAxis.labels.fontSize = 6
    ch.valueAxis.labelTextFormat = lambda v: f"{v / 1000:,.0f}k"
    ch.valueAxis.strokeColor = LINE
    ch.bars[0].fillColor, ch.bars[1].fillColor = colors.HexColor("#0d9488"), colors.HexColor("#d97706")
    ch.bars.strokeColor = None
    d.add(ch)
    d.add(String(30, height - 6, "Money in (above zero) and out (below zero), last 52 active weeks, Rs",
                 fontSize=7, fillColor=MUTED, fontName="Helvetica"))
    return d


def _pairs(items, style):
    rows = []
    for i in range(0, len(items), 2):
        row = []
        for k, v in items[i:i + 2]:
            row += [Paragraph(k, style), v]
        rows.append(row + ["", ""] * (2 - len(items[i:i + 2])))
    return rows


def case_report(*, account_id, run, score, band, threshold, rank, total, label, reasons, profile,
                weekly, counterparties, trail, decisions) -> bytes:
    """reasons: list of (signal, value, impact). profile: list of (signal, value)."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title=f"FreezeDesk case report {account_id}", author="FreezeDesk")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], alignment=0, fontSize=17, textColor=INK, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading3"], fontSize=10.5, textColor=INK, spaceBefore=8, spaceAfter=3)
    small = ParagraphStyle("s", parent=ss["Normal"], fontSize=8, textColor=MUTED, leading=10)
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9, textColor=INK, leading=12)
    bc = BAND.get(band, MUTED).hexval()[2:]
    story = [
        Paragraph(f"Case report: {account_id}", h1),
        Paragraph(f"FreezeDesk · model run {run} · generated {datetime.now():%d %b %Y, %H:%M}", small),
        Spacer(1, 6),
        _table([["Mule score", "Risk band", "Rank", "Known label"],
                [f"{score:.3f}  (threshold {threshold:.2f})",
                 Paragraph(f'<font color="#{bc}"><b>{band}</b></font>', body),
                 f"#{rank:,} of {total:,}", label]], [50 * mm, 35 * mm, 40 * mm, 45 * mm]),
        Paragraph("Why the model scored it this way", h2),
        _table([["Signal", "Value", "Impact (SHAP)"]] +
               [[Paragraph(s, body), v, f"{i:+.2f}"] for s, v, i in reasons], [100 * mm, 40 * mm, 30 * mm]),
        Paragraph("Profile", h2),
        _table(_pairs(profile, body), [60 * mm, 25 * mm, 60 * mm, 25 * mm], header=False),
        Paragraph("Money in and out", h2),
        _flow_chart(weekly),
    ]
    if trail:
        story += [Paragraph("Money network", h2),
                  Paragraph(f"One step out (accounts sharing a counterparty): <b>{trail['hop1']:,}</b> accounts, "
                            f"<b>{trail['hop1_mules']}</b> known mules. Two steps out (explored part): "
                            f"<b>{trail['hop2']:,}</b> accounts, <b>{trail['hop2_mules']}</b> known mules.", body)]
    if counterparties is not None and len(counterparties):
        story += [Spacer(1, 4), _table([["Counterparty", "Other accounts using it", "Known mules among them"]] +
                                       [[str(r.cp), f"{int(r.other_accounts):,}", str(int(r.known_mules))]
                                        for r in counterparties.head(5).itertuples()], [50 * mm, 60 * mm, 60 * mm])]
    story.append(Paragraph("Officer decisions", h2))
    if decisions is not None and len(decisions):
        story.append(_table([["Time", "Officer", "Decision", "Note"]] +
                            [[str(r.time), str(r.officer), str(r.decision), Paragraph(str(r.note), body)]
                             for r in decisions.fillna("").itertuples()], [35 * mm, 30 * mm, 30 * mm, 75 * mm]))
    else:
        story.append(Paragraph("No decision recorded yet.", body))
    story += [Spacer(1, 10), Paragraph(
        "The score is a recommendation from a statistical model. It is not proof of wrongdoing. "
        "Any hold or freeze must be decided and recorded by an authorised officer.", small)]
    doc.build(story)
    return buf.getvalue()

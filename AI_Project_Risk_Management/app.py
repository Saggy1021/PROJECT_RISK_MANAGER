"""
app.py — AI Project Risk Management System
Main Streamlit UI entry point.

Run: streamlit run app.py
"""
import asyncio
import sys
import logging
import threading
from datetime import datetime
from pathlib import Path

# ── Windows asyncio fix ───────────────────────────────────────
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent))

from config import RISK_COLORS, AGENT_META, score_to_level
from utils.project_store import ProjectModel, project_store
from tools.vector_store import vector_store, upload_pdf_to_s3
from agents.crew_manager import run_crew_pipeline
from agents.chat_agent import chat as chat_agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)
# ── PDF Report Generator ──────────────────────────────────────
def generate_risk_pdf(project, analysis: dict) -> bytes:
    from io import BytesIO
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage
    from reportlab.lib.enums import TA_CENTER
    from reportlab.graphics.shapes import Drawing, Rect, String, Line, PolyLine
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics import renderPDF
    RISK_RGB = {"CRITICAL": colors.HexColor("#ff2d55"), "HIGH": colors.HexColor("#ff6b35"), "MEDIUM": colors.HexColor("#ffd166"), "LOW": colors.HexColor("#06d6a0")}
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=20*mm, leftMargin=20*mm, topMargin=20*mm, bottomMargin=20*mm)
    styles = getSampleStyleSheet()
    story = []
    title_s = ParagraphStyle("t", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#00d4aa"), spaceAfter=4, fontName="Helvetica-Bold")
    sub_s   = ParagraphStyle("s", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#94a3b8"), spaceAfter=10)
    h2_s    = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#00d4aa"), spaceBefore=12, spaceAfter=5, fontName="Helvetica-Bold")
    body_s  = ParagraphStyle("b", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#1e293b"), leading=13, spaceAfter=5)
    foot_s  = ParagraphStyle("f", fontSize=7, textColor=colors.HexColor("#64748b"), alignment=TA_CENTER, spaceBefore=4)
    level = analysis.get("overallRiskLevel", "HIGH")
    score = analysis.get("overallRiskScore", 50)
    rc    = RISK_RGB.get(level, colors.HexColor("#ff6b35"))
    now_str = datetime.now().strftime("%d %b %Y %H:%M") + " IST"
    story.append(Paragraph(f"AI Risk Report — {project.name}", title_s))
    story.append(Paragraph(f"{project.sector} · {project.region} · ${project.budget:,.0f} · {project.timeline_months} months · {now_str}", sub_s))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1e2d3d")))
    story.append(Spacer(1, 6))
    banner = Table([[Paragraph(f"<b>{level} RISK</b>", ParagraphStyle("bl", fontSize=15, textColor=rc, fontName="Helvetica-Bold")), Paragraph(f"<b>{score}/100</b>", ParagraphStyle("bs", fontSize=26, textColor=rc, fontName="Helvetica-Bold", alignment=TA_CENTER))]], colWidths=["70%","30%"])
    banner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#0d1829")),("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10),("LEFTPADDING",(0,0),(-1,-1),14),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    story.append(banner)
    story.append(Spacer(1, 8))
    if analysis.get("executiveSummary"):
        story.append(Paragraph("Executive Summary", h2_s))
        story.append(Paragraph(analysis["executiveSummary"], body_s))
    story.append(Paragraph("Project Parameters", h2_s))
    params = [["Completion",f"{project.completion_pct}%","Delay",f"{project.schedule_delay_weeks}w"],["Payment",project.payment_status,"Resources",project.resource_status],["Resignations",str(project.resignations),"Client Sat.",project.client_satisfaction],["Tech Debt",project.tech_debt,"Critical Res.",str(project.critical_resources)]]
    pt = Table(params, colWidths=["25%","25%","25%","25%"])
    pt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#f8fafc")),("FONTSIZE",(0,0),(-1,-1),8),("TEXTCOLOR",(0,0),(0,-1),colors.HexColor("#64748b")),("TEXTCOLOR",(2,0),(2,-1),colors.HexColor("#64748b")),("TEXTCOLOR",(1,0),(1,-1),colors.HexColor("#0f172a")),("TEXTCOLOR",(3,0),(3,-1),colors.HexColor("#0f172a")),("FONTNAME",(1,0),(1,-1),"Helvetica-Bold"),("FONTNAME",(3,0),(3,-1),"Helvetica-Bold"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("LEFTPADDING",(0,0),(-1,-1),8),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#e2e8f0"))]))
    story.append(pt)
    top_risks = analysis.get("topRisks",[])
    if top_risks:
        story.append(Paragraph("Top Risks", h2_s))
        rd = [["Risk","Impact","Probability","Description"]]
        for r in top_risks:
            rd.append([r.get("risk",""),r.get("impact",""),r.get("probability",""),Paragraph(r.get("description","")[:120],ParagraphStyle("rd",fontSize=7,leading=10))])
        rt = Table(rd, colWidths=["22%","12%","14%","52%"])
        rt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1e2d3d")),("BACKGROUND",(0,1),(-1,-1),colors.HexColor("#f8fafc")),("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#ffffff")),("TEXTCOLOR",(0,1),(-1,-1),colors.HexColor("#0f172a")),("FONTSIZE",(0,0),(-1,-1),8),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("LEFTPADDING",(0,0),(-1,-1),7),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#e2e8f0")),("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.append(rt)
    strategies = analysis.get("mitigationStrategies",[])
    if strategies:
        story.append(Paragraph("Mitigation Strategies", h2_s))
        md = [["Priority","Action","Owner","Timeline"]]
        for s in sorted(strategies, key=lambda x: {"IMMEDIATE":0,"SHORT_TERM":1,"LONG_TERM":2}.get(x.get("priority",""),1)):
            md.append([s.get("priority",""),Paragraph(s.get("action","")[:100],ParagraphStyle("ma",fontSize=7,leading=10)),s.get("owner",""),s.get("timeline","")])
        mt = Table(md, colWidths=["18%","44%","22%","16%"])
        mt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1e2d3d")),("BACKGROUND",(0,1),(-1,-1),colors.HexColor("#f8fafc")),("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#ffffff")),("TEXTCOLOR",(0,1),(-1,-1),colors.HexColor("#0f172a")),("FONTSIZE",(0,0),(-1,-1),8),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("LEFTPADDING",(0,0),(-1,-1),7),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#e2e8f0")),("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.append(mt)
    kpis = analysis.get("kpis",[])
    if kpis:
        story.append(Paragraph("Key Performance Indicators", h2_s))
        kd = [["Metric","Value","Trend"]]
        for k in kpis:
            arrow = {"UP":"Up","DOWN":"Down","STABLE":"Stable"}.get(k.get("trend",""),"")
            kd.append([k.get("metric",""),k.get("value",""),arrow])
        kt = Table(kd, colWidths=["50%","25%","25%"])
        kt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1e2d3d")),("BACKGROUND",(0,1),(-1,-1),colors.HexColor("#f8fafc")),("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#ffffff")),("TEXTCOLOR",(0,1),(-1,-1),colors.HexColor("#0f172a")),("FONTSIZE",(0,0),(-1,-1),8),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),("LEFTPADDING",(0,0),(-1,-1),7),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#e2e8f0"))]))
        story.append(kt)
    recs = analysis.get("recommendations",[])
    if recs:
        story.append(Paragraph("Strategic Recommendations", h2_s))
        for i, r in enumerate(recs, 1):
            story.append(Paragraph(f"{i}. {r}", body_s))

    # ── Market Analysis Results ───────────────────────────────
    ma_agent    = analysis.get("agents", {}).get("market", {})
    market_data = analysis.get("marketData", {})
    ma_findings = ma_agent.get("findings", "")
    ma_score    = ma_agent.get("riskScore", "")
    ma_level    = ma_agent.get("riskLevel", "")
    if ma_findings or market_data:
        story.append(Paragraph("Market Analysis", h2_s))
        if ma_findings:
            story.append(Paragraph(ma_findings,
                ParagraphStyle("mab", fontSize=9, textColor=colors.HexColor("#1e293b"), leading=14, spaceAfter=4)))
        if ma_score and ma_level:
            story.append(Paragraph(
                f"Market Risk Score: {ma_score}/100 | Level: {ma_level}",
                ParagraphStyle("msc", fontSize=8, textColor=colors.HexColor("#64748b"), spaceAfter=4)
            ))

    # ── Risk Score Trend ─────────────────────────────────────
    risk_history = getattr(project, "risk_history", [])
    if risk_history and len(risk_history) >= 2:
        story.append(Paragraph("Risk Score Trend", h2_s))

        # Line chart matching the website UI style
        RISK_HEX = {"CRITICAL": "#ff2d55", "HIGH": "#ff6b35", "MEDIUM": "#ffd166", "LOW": "#06d6a0"}
        scores = [h.get("score", 0) for h in risk_history[-10:]]
        times  = [h.get("timestamp", "")[:10] for h in risk_history[-10:]]
        levels = [h.get("level", "MEDIUM") for h in risk_history[-10:]]
        n      = len(scores)
        if n >= 2:
            story.append(Spacer(1, 6))
            CHART_W, CHART_H = 460, 120
            PAD_L, PAD_R, PAD_T, PAD_B = 40, 55, 14, 28
            plot_w = CHART_W - PAD_L - PAD_R
            plot_h = CHART_H - PAD_T - PAD_B

            d = Drawing(CHART_W, CHART_H)

            # Background
            d.add(Rect(PAD_L, PAD_B, plot_w, plot_h,
                       fillColor=colors.HexColor("#f8fafc"),
                       strokeColor=colors.HexColor("#e2e8f0"), strokeWidth=0.5))

            # Threshold lines: CRITICAL=75, HIGH=50, MEDIUM=25
            thresholds = [(75, "#ff2d55", "CRITICAL"), (50, "#ff6b35", "HIGH"), (25, "#ffd166", "MEDIUM")]
            for tv, tc, tl in thresholds:
                ty = PAD_B + (tv / 100) * plot_h
                d.add(Line(PAD_L, ty, PAD_L + plot_w, ty,
                           strokeColor=colors.HexColor(tc), strokeWidth=0.6,
                           strokeDashArray=[3, 2]))
                d.add(String(PAD_L + plot_w + 2, ty - 3, tl,
                             fontSize=5.5, fillColor=colors.HexColor(tc),
                             fontName="Helvetica-Bold"))

            # Y-axis labels + "Risk Score" rotated title
            for yv in [0, 25, 50, 75, 100]:
                yy = PAD_B + (yv / 100) * plot_h
                d.add(String(PAD_L - 16, yy - 3, str(yv),
                             fontSize=5.5, fillColor=colors.HexColor("#94a3b8")))
            # Rotated Y-axis title using Group.transform (6-tuple affine matrix)
            from reportlab.graphics.shapes import Group
            _lbl = Group(
                String(0, 0, "Risk Score", fontSize=6, fillColor=colors.HexColor("#64748b"), fontName="Helvetica")
            )
            _lbl.transform = (0, 1, -1, 0, 8, PAD_B + plot_h / 2 - 15)
            d.add(_lbl)

            # X positions for each data point
            def px(i): return PAD_L + (i / (n - 1)) * plot_w if n > 1 else PAD_L + plot_w / 2
            def py(s): return PAD_B + (s / 100) * plot_h

            # Teal line connecting all points
            pts = []
            for i, sc in enumerate(scores):
                pts.extend([px(i), py(sc)])
            d.add(PolyLine(pts, strokeColor=colors.HexColor("#00d4aa"),
                           strokeWidth=1.8, strokeDashArray=None))

            # Coloured markers (filled circles) per risk level
            for i, (sc, lv) in enumerate(zip(scores, levels)):
                mc = colors.HexColor(RISK_HEX.get(lv, "#ff6b35"))
                cx, cy = px(i), py(sc)
                # Outer ring (dark border)
                d.add(Rect(cx - 4.5, cy - 4.5, 9, 9,
                           fillColor=colors.HexColor("#060a12"),
                           strokeColor=colors.HexColor("#060a12"), strokeWidth=0,
                           rx=4.5, ry=4.5))
                # Coloured fill
                d.add(Rect(cx - 3.5, cy - 3.5, 7, 7,
                           fillColor=mc, strokeColor=mc, strokeWidth=0,
                           rx=3.5, ry=3.5))
                # Score label above marker
                d.add(String(cx - 5, cy + 6, str(sc),
                             fontSize=5.5, fillColor=colors.HexColor("#334155"),
                             fontName="Helvetica-Bold"))

            # X-axis date+time labels (2 lines like website)
            for i, ts_raw in enumerate(risk_history[-10:]):
                raw = ts_raw.get("timestamp", "")
                try:
                    from datetime import datetime as _dt
                    dt  = _dt.fromisoformat(raw)
                    ln1 = dt.strftime("%d %b")
                    ln2 = dt.strftime("%H:%M")
                except Exception:
                    ln1 = raw[:10]
                    ln2 = ""
                lx = px(i)
                d.add(String(lx - 8, PAD_B - 10, ln1, fontSize=5, fillColor=colors.HexColor("#64748b")))
                if ln2:
                    d.add(String(lx - 8, PAD_B - 17, ln2, fontSize=5, fillColor=colors.HexColor("#64748b")))

            story.append(d)
            trend_dir = "↑ Increasing" if scores[-1] > scores[0] else "↓ Decreasing" if scores[-1] < scores[0] else "→ Stable"
            story.append(Paragraph(
                f"Showing last {n} analyses · Current: {scores[-1]}/100 · {trend_dir} trend",
                ParagraphStyle("tc", fontSize=7, textColor=colors.HexColor("#64748b"),
                               alignment=TA_CENTER, spaceBefore=2)
            ))
    elif len(getattr(project, "risk_history", [])) == 1:
        story.append(Paragraph("Risk Score Trend", h2_s))
        story.append(Paragraph(
            "Only one analysis recorded. Run analysis again to see trend data.",
            ParagraphStyle("nt", fontSize=8, textColor=colors.HexColor("#64748b"), spaceAfter=4)
        ))

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#e2e8f0")))
    story.append(Paragraph(f"Generated by AI Project Risk Manager · CrewAI · {now_str}", foot_s))
    doc.build(story)
    return buffer.getvalue()



# ══════════════════════════════════════════════════════════════
# THREAD-SAFE SHARED STATE
# Background threads cannot access st.session_state.
# All mutable data shared with threads lives here instead.
# ══════════════════════════════════════════════════════════════
_lock = threading.Lock()
_thread_state = {
    "is_analyzing":        False,
    "monitor_running":     False,
    "analyses":            {},
    "market_data":         None,
    "agent_logs":          [],
    "analyze_all_status":  "",
    "last_auto_run":       None,
    "pdf_upload_pending":  set(),
    "pdf_upload_msg":      "",
    "pdf_upload_project":  None,
}

def _ts_get(key):
    with _lock:
        return _thread_state[key]

def _ts_set(key, value):
    with _lock:
        _thread_state[key] = value

def _ts_update_analyses(pid, result):
    with _lock:
        _thread_state["analyses"][pid] = result

def _ts_add_log(agent_id, msg, t="info"):
    entry = {"agent": agent_id, "msg": msg, "type": t, "time": datetime.now().strftime("%H:%M:%S")}
    with _lock:
        _thread_state["agent_logs"].insert(0, entry)
        _thread_state["agent_logs"] = _thread_state["agent_logs"][:100]

# ── Page config ───────────────────────────────────────────────
st.set_page_config(page_title="AI Project Risk Manager", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap');
html, body, [class*="css"] { font-family: 'JetBrains Mono', monospace; }
.stApp { background-color: #060a12; color: #e2e8f0; }
.main .block-container { padding: 1.5rem 2rem; }
div[data-testid="metric-container"] { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 12px; }
section[data-testid="stSidebar"] { background: rgba(6,10,18,0.98); border-right: 1px solid rgba(255,255,255,0.06); }
.stButton > button { background: linear-gradient(135deg, #00d4aa, #0891b2); color: #060a12; font-family: 'JetBrains Mono', monospace; font-weight: 700; border: none; border-radius: 8px; }
.stTabs [data-baseweb="tab"] { background: transparent; color: #64748b; font-family: 'JetBrains Mono', monospace; font-size: 12px; }
.stTabs [aria-selected="true"] { color: #00d4aa; border-bottom: 2px solid #00d4aa; background: transparent; }
.risk-CRITICAL { color:#ff2d55; background:rgba(255,45,85,0.12); border:1px solid #ff2d55; padding:2px 10px; border-radius:20px; font-size:11px; font-weight:800; }
.risk-HIGH     { color:#ff6b35; background:rgba(255,107,53,0.12); border:1px solid #ff6b35; padding:2px 10px; border-radius:20px; font-size:11px; font-weight:800; }
.risk-MEDIUM   { color:#ffd166; background:rgba(255,209,102,0.12); border:1px solid #ffd166; padding:2px 10px; border-radius:20px; font-size:11px; font-weight:800; }
.risk-LOW      { color:#06d6a0; background:rgba(6,214,160,0.12); border:1px solid #06d6a0; padding:2px 10px; border-radius:20px; font-size:11px; font-weight:800; }
.log-line { font-family:'JetBrains Mono',monospace; font-size:11px; padding:3px 0; border-bottom:1px solid rgba(255,255,255,0.03); }
.chat-user { background:rgba(0,212,170,0.1); border:1px solid rgba(0,212,170,0.2); border-radius:12px 12px 2px 12px; padding:12px 16px; margin-bottom:12px; }
.chat-bot  { background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.07); border-radius:12px 12px 12px 2px; padding:12px 16px; margin-bottom:12px; }
.monitor-active { color:#06d6a0; background:rgba(6,214,160,0.1); border:1px solid rgba(6,214,160,0.3); border-radius:8px; padding:6px 10px; font-size:11px; }
.monitor-idle   { color:#475569; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:8px; padding:6px 10px; font-size:11px; }
.bg-running     { color:#ffd166; background:rgba(255,209,102,0.1); border:1px solid rgba(255,209,102,0.3); border-radius:8px; padding:8px 12px; font-size:11px; margin-top:8px; }
</style>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────
for k, v in {
    "chat_history":   [],
    "selected_id":    None,
    "chroma_ready":   False,
    "auto_monitor":   False,
    "monitor_interval": 60,
    "pdf_s3_uploads":  {},
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sync thread state → session state on every rerun ─────────
st.session_state.is_analyzing       = _ts_get("is_analyzing")
st.session_state.monitor_running    = _ts_get("monitor_running")
st.session_state.analyses           = dict(_ts_get("analyses"))
st.session_state.market_data        = _ts_get("market_data")
st.session_state.agent_logs         = list(_ts_get("agent_logs"))
st.session_state.analyze_all_status = _ts_get("analyze_all_status")
with _lock:
    st.session_state.pdf_upload_pending  = set(_thread_state.get("pdf_upload_pending", set()))
    st.session_state.pdf_upload_msg      = _thread_state.get("pdf_upload_msg", "")
    st.session_state.pdf_upload_project  = _thread_state.get("pdf_upload_project")

# ── Init ChromaDB ─────────────────────────────────────────────
if not st.session_state.chroma_ready:
    with st.spinner("Initializing ChromaDB knowledge base..."):
        st.session_state.chroma_ready = vector_store.initialize()

# ── Restore previous scores from disk on first load ──────────
if not st.session_state.analyses:
    for p in project_store.list_all():
        fresh = project_store.get(p.id)
        if fresh and fresh.last_analysis:
            _ts_update_analyses(p.id, fresh.last_analysis)
        elif fresh and fresh.last_risk_score and fresh.last_risk_level:
            _ts_update_analyses(p.id, {
                "overallRiskScore":     fresh.last_risk_score,
                "overallRiskLevel":     fresh.last_risk_level,
                "executiveSummary":     f"Last analyzed: {fresh.last_risk_score}/100 ({fresh.last_risk_level}). Run analysis to refresh.",
                "agents":               {},
                "topRisks":             [],
                "mitigationStrategies": [],
                "kpis":                 [],
                "recommendations":      [],
            })
    st.session_state.analyses = dict(_ts_get("analyses"))

# ══════════════════════════════════════════════════════════════
# BACKGROUND ANALYSIS FUNCTIONS
# These run in threads — use _ts_* helpers, NOT st.session_state
# ══════════════════════════════════════════════════════════════
def _do_single_analysis(project: ProjectModel):
    """Core pipeline — safe to call from any thread."""
    try:
        result = run_crew_pipeline(project, log_callback=_ts_add_log)
        _ts_update_analyses(project.id, result)
        if result.get("marketData"):
            _ts_set("market_data", result["marketData"])
        project_store.update_risk(
            project.id,
            result.get("overallRiskLevel", "HIGH"),
            result.get("overallRiskScore", 50),
            analysis=result,
        )
        # Upload PDF to S3 immediately in the background thread
        try:
            fresh_p = project_store.get(project.id)
            if fresh_p:
                pdf_bytes = generate_risk_pdf(fresh_p, result)
                fname     = f"risk_report_{fresh_p.name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
                s3_key    = upload_pdf_to_s3(pdf_bytes, fname)
                if s3_key:
                    with _lock:
                        _thread_state["pdf_upload_msg"] = f"📤 Report saved to S3: reports/{fname}"
                        _thread_state["pdf_upload_project"] = project.id
                else:
                    with _lock:
                        _thread_state["pdf_upload_msg"] = ""
        except Exception as pdf_err:
            logger.error(f"PDF S3 upload failed: {pdf_err}")
            with _lock:
                _thread_state["pdf_upload_msg"] = f"⚠️ PDF upload failed: {pdf_err}"
    except Exception as e:
        _ts_add_log("manager", f"Error: {e}", "error")
        logger.error(f"Analysis error for {project.name}: {e}")
    finally:
        _ts_set("is_analyzing", False)

def run_analysis_background(project: ProjectModel):
    """Launch single project analysis in background thread."""
    if _ts_get("is_analyzing"):
        return
    _ts_set("is_analyzing", True)
    _ts_set("agent_logs", [])
    thread = threading.Thread(target=_do_single_analysis, args=(project,), daemon=True)
    thread.start()

def _run_all_background(projects):
    """Analyze all projects sequentially in background thread."""
    import time
    _ts_set("monitor_running", True)
    _ts_set("analyze_all_status", "")
    for p in projects:
        # Wait for any running analysis to finish
        while _ts_get("is_analyzing"):
            time.sleep(2)
        _ts_set("is_analyzing", True)
        _ts_set("agent_logs", [])
        _ts_add_log("manager", f"Starting: {p.name}", "start")
        _do_single_analysis(p)
    _ts_set("analyze_all_status", f"✅ All projects analyzed at {datetime.now().strftime('%H:%M:%S')}")
    _ts_set("monitor_running", False)

def run_all_background(projects):
    """Launch all-project analysis in background thread."""
    if _ts_get("monitor_running") or _ts_get("is_analyzing"):
        return
    thread = threading.Thread(target=_run_all_background, args=(projects,), daemon=True)
    thread.start()

# ── Auto Monitor ──────────────────────────────────────────────
def should_auto_analyze() -> bool:
    if not st.session_state.auto_monitor:
        return False
    if _ts_get("is_analyzing") or _ts_get("monitor_running"):
        return False
    last = _ts_get("last_auto_run")
    if last is None:
        return True
    elapsed = (datetime.utcnow() - datetime.fromisoformat(last)).total_seconds() / 60
    return elapsed >= st.session_state.monitor_interval

def run_auto_monitor():
    if should_auto_analyze():
        projects = project_store.list_all()
        if projects:
            _ts_set("last_auto_run", datetime.utcnow().isoformat())
            _ts_add_log("manager", f"Auto-monitor: analyzing {len(projects)} projects in background", "start")
            run_all_background(projects)

run_auto_monitor()

# ══════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════
def badge(level: str) -> str:
    return f'<span class="risk-{level}">{level}</span>'

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div style="padding:8px 0 16px;border-bottom:1px solid rgba(255,255,255,0.06)"><div style="font-size:20px">🛡️ <b style="color:#00d4aa">AI POWERED PROJECT RISK MANAGER</b></div><div style="font-size:10px;color:#475569">AI · Multi-Agent · CrewAI · ChromaDB</div></div>', unsafe_allow_html=True)

    if st.session_state.market_data:
        st.markdown("**📡 Market Pulse**")
        for entry in st.session_state.market_data.get("indicators", {}).values():
            if entry.get("value") is not None:
                c1, c2 = st.columns([3, 1])
                c1.caption(entry["label"].split("(")[0][:20])
                c2.caption(f"**{entry['value']}**")

    st.markdown("---")
    st.markdown("**📁 Projects**")
    projects = project_store.list_all()
    if not projects:
        st.info("Add a project to start.")
    for p in projects:
        fresh = project_store.get(p.id)
        a     = st.session_state.analyses.get(p.id, {})
        level = a.get("overallRiskLevel") or (fresh.last_risk_level if fresh else None) or "—"
        score = a.get("overallRiskScore") or (fresh.last_risk_score if fresh else None) or p.risk_hint()
        color = RISK_COLORS.get(level, "#94a3b8")
        _cb, _db = st.columns([5, 1])
        with _cb:
            if st.button(f"{'▶ ' if st.session_state.selected_id == p.id else ''}{p.name[:20]}", key=f"p_{p.id}", use_container_width=True):
                st.session_state.selected_id = p.id
                st.rerun()
        with _db:
            if st.button("🗑", key=f"del_{p.id}", help=f"Delete {p.name}"):
                # 1. Remove ChromaDB reports for this project and sync to S3
                vector_store.delete_project_reports(p.id)
                # 2. Remove PDF files from S3
                vector_store.delete_project_pdfs_from_s3(p.name)
                # 3. Remove from Supabase
                project_store.delete(p.id)
                # 4. Clear from in-memory analyses
                _thread_state["analyses"].pop(p.id, None)
                if st.session_state.selected_id == p.id:
                    remaining = [x for x in project_store.list_all() if x.id != p.id]
                    st.session_state.selected_id = remaining[0].id if remaining else None
                st.rerun()
        st.markdown(f'<div style="display:flex;justify-content:space-between;font-size:10px;color:#475569;padding:0 4px 8px"><span>{p.sector}</span><span style="color:{color};font-weight:700">{level} {score}/100</span></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**🛠️ Maintenance**")
    if st.button("🗂️ Clear Old Reports", use_container_width=True, help="Remove all rpt_* entries from ChromaDB"):
        count = vector_store.clear_old_reports()
        st.success(f"Cleared {count} old reports from ChromaDB")
    st.markdown("---")
    # Background running indicator
    if st.session_state.is_analyzing or st.session_state.monitor_running:
        st.markdown('<div class="bg-running">⏳ Analysis running in background<br><span style="color:#94a3b8">App remains fully usable!</span></div>', unsafe_allow_html=True)
    if st.button("🔄 Refresh Results", use_container_width=True):
        st.rerun()

    # ── Auto Monitor ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("**⏱️ Continuous Monitor**")
    c1, c2 = st.columns(2)
    with c1:
        auto = st.toggle("Enable", value=st.session_state.auto_monitor, key="auto_toggle")
        if auto != st.session_state.auto_monitor:
            st.session_state.auto_monitor = auto
            _ts_set("last_auto_run", None)
            st.rerun()
    with c2:
        interval = st.selectbox("Interval", [30, 60, 120, 240],
            index=[30, 60, 120, 240].index(st.session_state.monitor_interval),
            format_func=lambda x: f"{x}m", label_visibility="collapsed", key="mon_interval")
        if interval != st.session_state.monitor_interval:
            st.session_state.monitor_interval = interval

    if st.session_state.auto_monitor:
        last = _ts_get("last_auto_run")
        if last:
            elapsed = int((datetime.utcnow() - datetime.fromisoformat(last)).total_seconds() / 60)
            next_in = max(0, st.session_state.monitor_interval - elapsed)
            st.markdown(f'<div class="monitor-active">🟢 Active · Next in <b>{next_in}m</b><br>Last: {datetime.fromisoformat(last).strftime("%H:%M:%S")}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="monitor-active">🟢 Active · Runs on next refresh</div>', unsafe_allow_html=True)
        if st.button("▶ Run Now", use_container_width=True, disabled=bool(st.session_state.monitor_running)):
            _ts_set("last_auto_run", None)
            st.rerun()
    else:
        st.markdown('<div class="monitor-idle">⚪ Disabled</div>', unsafe_allow_html=True)


def _safe_idx(options, value, default=0):
    """Case-insensitive index lookup with fallback."""
    if value is None:
        return default
    v = str(value).strip()
    # exact match first
    if v in options:
        return options.index(v)
    # case-insensitive
    vl = v.lower()
    for i, o in enumerate(options):
        if o.lower() == vl:
            return i
    return default

# ── TABS ──────────────────────────────────────────────────────
t1, t2, t3, t4, t5 = st.tabs(["📊 Dashboard", "🔬 Risk Analysis", "💬 AI Chat", "➕ Add Project", "📋 Portfolio"])

# ══════════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════
with t1:
    projects = project_store.list_all()
    if not st.session_state.selected_id and projects:
        st.session_state.selected_id = projects[0].id
    project = project_store.get(st.session_state.selected_id) if st.session_state.selected_id else None

    if not project:
        st.markdown('<div style="text-align:center;padding:80px;color:#334155"><div style="font-size:48px">🛡️</div><div style="font-size:16px;margin-top:12px">Add a project to begin monitoring</div></div>', unsafe_allow_html=True)
    else:
        analysis = st.session_state.analyses.get(project.id)
        col_h, col_b = st.columns([3, 1])
        with col_h:
            st.markdown(f"## {project.name}")
            st.markdown(f'<span style="font-size:12px;color:#64748b">{project.sector} · {project.region} · ${project.budget:,.0f}</span>', unsafe_allow_html=True)
            if st.session_state.auto_monitor:
                st.markdown(f'<span style="font-size:10px;color:#06d6a0">🟢 Continuous monitoring active · every {st.session_state.monitor_interval}m · runs in background</span>', unsafe_allow_html=True)
        with col_b:
            if st.button("🔬 RUN RISK ANALYSIS", use_container_width=True, disabled=st.session_state.is_analyzing):
                run_analysis_background(project)
                st.rerun()

        st.markdown("---")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Completion",          f"{project.completion_pct}%")
        c2.metric("Schedule Delay",      f"+{project.schedule_delay_weeks}w", delta=f"-{project.schedule_delay_weeks}w" if project.schedule_delay_weeks else None, delta_color="inverse")
        c3.metric("Payment",             project.payment_status.replace("_", " "))
        c4.metric("Resignations",        project.resignations, delta=f"+{project.resignations}" if project.resignations else None, delta_color="inverse")
        c5.metric("Client Satisfaction", project.client_satisfaction)

        cl, cr = st.columns(2)
        with cl:
            st.markdown("#### Risk Dimensions")
            dims = [
                ("Financial", {"ON_TRACK":15,"DELAYED":55,"AT_RISK":75,"DEFAULT":95}.get(project.payment_status,30)),
                ("Schedule",  min(100, project.schedule_delay_weeks * 14 + 15)),
                ("Resource",  min(100, project.resignations*35 + {"STABLE":5,"AT_RISK":40,"CRITICAL":70}.get(project.resource_status,20))),
                ("Technical", {"LOW":15,"MEDIUM":40,"HIGH":65,"CRITICAL":90}.get(project.tech_debt,30)),
                ("Client",    {"HIGH":10,"MEDIUM":40,"LOW":70,"CRITICAL":95}.get(project.client_satisfaction,30)),
                ("Delivery",  int(min(100,(100-project.completion_pct)*0.4+project.schedule_delay_weeks*8))),
            ]
            if analysis:
                agent_dims = analysis.get("agents",{}).get("risk",{}).get("dimensions",[])
                if agent_dims:
                    dims = [(d["name"].replace(" Risk",""), d["score"]) for d in agent_dims]
            fig = go.Figure()
            for name, score in dims:
                c = RISK_COLORS[score_to_level(score)]
                fig.add_trace(go.Bar(name=name, x=[score], y=[name], orientation="h", marker_color=c, marker_line_width=0, text=f"{score}", textposition="inside", textfont={"size":11,"color":"#060a12","family":"JetBrains Mono"}))
            fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", height=280, margin=dict(l=0,r=20,t=10,b=10), xaxis=dict(range=[0,100],gridcolor="rgba(255,255,255,0.05)",tickfont=dict(size=10,color="#475569")), yaxis=dict(tickfont=dict(size=10,color="#94a3b8",family="JetBrains Mono")), barmode="overlay")
            st.plotly_chart(fig, use_container_width=True)

        with cr:
            st.markdown("#### Risk Score Gauge")
            score = (analysis or {}).get("overallRiskScore") or project.risk_hint()
            level = score_to_level(score)
            gc    = RISK_COLORS[level]
            fig2  = go.Figure(go.Indicator(mode="gauge+number", value=score,
                title={"text": f"{level} RISK", "font":{"size":13,"color":gc,"family":"JetBrains Mono"}},
                gauge={"axis":{"range":[0,100],"tickfont":{"size":9,"color":"#475569"}}, "bar":{"color":gc}, "bgcolor":"rgba(255,255,255,0.04)", "borderwidth":0,
                    "steps":[{"range":[0,25],"color":"rgba(6,214,160,0.1)"},{"range":[25,50],"color":"rgba(255,209,102,0.1)"},{"range":[50,75],"color":"rgba(255,107,53,0.1)"},{"range":[75,100],"color":"rgba(255,45,85,0.1)"}]},
                number={"font":{"size":40,"color":gc,"family":"JetBrains Mono"}}))
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280, margin=dict(l=20,r=20,t=20,b=20))
            st.plotly_chart(fig2, use_container_width=True)

        if analysis and analysis.get("executiveSummary"):
            st.info(f"**Executive Summary:** {analysis['executiveSummary']}")

        # ── Risk Trend Chart ──────────────────────────────────────
        fresh_p = project_store.get(project.id)
        history = fresh_p.risk_history if fresh_p else []
        if len(history) >= 2:
            st.markdown("#### 📈 Risk Score Trend")
            from zoneinfo import ZoneInfo
            IST = ZoneInfo("Asia/Kolkata")
            times  = [datetime.fromisoformat(h["timestamp"]).replace(tzinfo=ZoneInfo("UTC")).astimezone(IST).strftime("%d %b %H:%M IST") for h in history]
            scores = [h["score"] for h in history]
            levels = [h["level"] for h in history]
            colors = [RISK_COLORS.get(l, "#ff6b35") for l in levels]
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=times, y=scores,
                mode="lines+markers",
                line=dict(color="#00d4aa", width=2),
                marker=dict(color=colors, size=10, line=dict(color="#060a12", width=1)),
                hovertemplate="<b>%{x}</b><br>Risk Score: %{y}<extra></extra>",
            ))
            fig_trend.add_hline(y=75, line_dash="dash", line_color="#ff2d55", annotation_text="CRITICAL", annotation_font_color="#ff2d55", annotation_font_size=10)
            fig_trend.add_hline(y=50, line_dash="dash", line_color="#ff6b35", annotation_text="HIGH", annotation_font_color="#ff6b35", annotation_font_size=10)
            fig_trend.add_hline(y=25, line_dash="dash", line_color="#ffd166", annotation_text="MEDIUM", annotation_font_color="#ffd166", annotation_font_size=10)
            fig_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
                height=250, margin=dict(l=0,r=60,t=10,b=10),
                xaxis=dict(tickfont=dict(size=9, color="#475569"), gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(range=[0,100], tickfont=dict(size=9, color="#475569"), gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        elif len(history) == 1:
            st.caption("📈 Run analysis at least twice to see risk trend chart")

        if st.session_state.agent_logs:
            with st.expander("🔄 Agent Activity Log", expanded=False):
                for entry in st.session_state.agent_logs[:25]:
                    meta   = AGENT_META.get(entry["agent"], {})
                    tcolor = {"result":"#00d4aa","data":"#7c6cf8","error":"#ff2d55","start":"#ffd166"}.get(entry["type"],"#64748b")
                    st.markdown(f'<div class="log-line"><span style="color:#334155">{entry["time"]}</span> &nbsp;<span style="color:{meta.get("color","#64748b")}">{meta.get("icon","⚙")} {entry["agent"].upper()}</span> &nbsp;<span style="color:{tcolor}">{entry["msg"]}</span></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — RISK ANALYSIS
# ══════════════════════════════════════════════════════════════
with t2:
    projects = project_store.list_all()
    project  = project_store.get(st.session_state.selected_id) if st.session_state.selected_id else (projects[0] if projects else None)
    if not project:
        st.info("Add a project first.")
    else:
        ch, cb = st.columns([3, 1])
        with ch:
            st.markdown(f"## 🔬 Risk Analysis — {project.name}")
        with cb:
            if st.button("🚀 RUN / REFRESH", use_container_width=True, disabled=st.session_state.is_analyzing):
                run_analysis_background(project)
                st.rerun()

        analysis = st.session_state.analyses.get(project.id)
        if not analysis:
            st.markdown('<div style="text-align:center;padding:60px;color:#334155"><div style="font-size:36px">🔬</div><div style="margin-top:10px">Click RUN to start the CrewAI pipeline</div></div>', unsafe_allow_html=True)
        else:
            level = analysis.get("overallRiskLevel","HIGH")
            score = analysis.get("overallRiskScore", 50)
            bc    = RISK_COLORS.get(level,"#ff6b35")
            st.markdown(f'<div style="background:{bc}15;border:1px solid {bc}40;border-radius:12px;padding:20px 24px;margin-bottom:20px;display:flex;justify-content:space-between;align-items:center"><div><div style="margin-bottom:10px">{badge(level)}</div><div style="font-size:13px;color:#cbd5e1;line-height:1.7">{analysis.get("executiveSummary","")}</div><div style="font-size:10px;color:#334155;margin-top:6px">Pipeline: CrewAI · {analysis.get("analyzed_at","")[:19].replace("T"," ")} UTC</div></div><div style="text-align:center;min-width:90px"><div style="font-size:52px;font-weight:800;color:{bc}">{score}</div><div style="font-size:10px;color:#475569">RISK SCORE</div></div></div>', unsafe_allow_html=True)

            st.markdown("### 🤖 Agent Outputs")
            ca, cb2 = st.columns(2)
            with ca:
                ma = analysis.get("agents",{}).get("market",{})
                with st.expander(f"📈 Market Analysis Agent — {ma.get('riskLevel','?')} ({ma.get('riskScore','?')}/100)", expanded=True):
                    st.markdown(f'<div style="font-size:12px;color:#94a3b8;line-height:1.7">{ma.get("findings","")}</div>', unsafe_allow_html=True)
                    for ins in ma.get("keyInsights",[]):
                        st.markdown(f"▸ {ins}")
                pa = analysis.get("agents",{}).get("project",{})
                with st.expander(f"🗂️ Project Status Agent — {pa.get('riskLevel','?')} ({pa.get('riskScore','?')}/100)", expanded=True):
                    st.markdown(f'<div style="font-size:12px;color:#94a3b8;line-height:1.7">{pa.get("findings","")}</div>', unsafe_allow_html=True)
                    hi = pa.get("healthIndicators",{})
                    if hi:
                        r1, r2 = st.columns(2)
                        r1.metric("Schedule",  hi.get("scheduleHealth","?"))
                        r2.metric("Team",      hi.get("teamHealth","?"))
                        r1.metric("Financial", hi.get("financialHealth","?"))
                        r2.metric("Delivery",  hi.get("deliveryHealth","?"))
                    for alert in pa.get("alerts",[]):
                        st.warning(f"⚡ {alert}")
            with cb2:
                ra = analysis.get("agents",{}).get("risk",{})
                with st.expander(f"⚠️ Risk Scoring Agent — {ra.get('riskLevel','?')} ({ra.get('riskScore','?')}/100)", expanded=True):
                    st.markdown(f'<div style="font-size:12px;color:#94a3b8;line-height:1.7">{ra.get("findings","")}</div>', unsafe_allow_html=True)
                    for d in ra.get("dimensions",[]):
                        r_c, r_b, r_s = st.columns([2,3,1])
                        r_c.caption(d["name"])
                        r_b.progress(d["score"]/100)
                        r_s.caption(f'**{d["score"]}**')
                        if d.get("rationale"):
                            st.caption(f"  ↳ {d['rationale']}")
                rep = analysis.get("agents",{}).get("reporting",{})
                with st.expander("📊 Reporting Agent — KPIs", expanded=True):
                    kpis = rep.get("kpis", analysis.get("kpis",[]))
                    for i in range(0, len(kpis), 2):
                        row  = kpis[i:i+2]
                        cols = st.columns(len(row))
                        for col, kpi in zip(cols, row):
                            arrow = {"UP":"↑","DOWN":"↓","STABLE":"→"}.get(kpi.get("trend",""),"")
                            col.metric(kpi["metric"], kpi["value"], delta=f"{arrow} {kpi.get('trend','')}", delta_color="inverse" if kpi.get("trend")=="UP" else "normal")

            top_risks = analysis.get("topRisks",[])
            if top_risks:
                st.markdown("### 🔴 Top Risks")
                cols = st.columns(len(top_risks))
                for col, risk in zip(cols, top_risks):
                    col.markdown(f'<div style="background:rgba(255,45,85,0.04);border:1px solid rgba(255,45,85,0.15);border-radius:10px;padding:14px"><div style="display:flex;justify-content:space-between;margin-bottom:8px">{badge(risk.get("impact","HIGH"))}<span style="font-size:12px;color:#ff6b35;font-weight:700">{risk.get("probability","?")}</span></div><div style="font-size:12px;font-weight:700;margin-bottom:6px">{risk.get("risk","")}</div><div style="font-size:11px;color:#64748b;line-height:1.6">{risk.get("description","")}</div></div>', unsafe_allow_html=True)

            strategies = analysis.get("mitigationStrategies",[])
            if strategies:
                st.markdown("### ✅ Mitigation Strategies")
                order = {"IMMEDIATE":0,"SHORT_TERM":1,"LONG_TERM":2}
                for s in sorted(strategies, key=lambda x: order.get(x.get("priority","SHORT_TERM"),1)):
                    p = s.get("priority","SHORT_TERM")
                    with st.expander(f"{p} — {s.get('action','')[:60]}", expanded=(p=="IMMEDIATE")):
                        c1, c2, c3 = st.columns([3,1,1])
                        c1.markdown(f"**Action:** {s.get('action','')}")
                        c2.markdown(f"**Owner:** {s.get('owner','')}")
                        c3.markdown(f"**Timeline:** {s.get('timeline','')}")
                        if s.get("expectedImpact"):
                            st.success(f"Expected: {s['expectedImpact']}")

            recs = analysis.get("recommendations",[])
            if recs:
                st.markdown("### 💡 Recommendations")
                for i, r in enumerate(recs, 1):
                    st.markdown(f"**{i}.** {r}")

            # ── Download PDF Report ───────────────────────────
            st.markdown("---")
            try:
                pdf_bytes = generate_risk_pdf(project, analysis)
                fname     = f"risk_report_{project.name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"

                # Show S3 upload result message (set by background thread)
                msg = st.session_state.get("pdf_upload_msg", "")
                pid = st.session_state.get("pdf_upload_project")
                if msg and pid == project.id:
                    if "⚠️" in msg:
                        st.warning(msg)
                    else:
                        st.success(msg)

                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_bytes,
                    file_name=fname,
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(f"PDF generation failed: {e}. Run: pip install reportlab")

            # ── Edit Parameters ───────────────────────────────
            st.markdown("---")
            with st.expander("✏️ Edit Project Parameters", expanded=False):

                # ── PDF Re-upload Section ─────────────────────
                st.markdown("#### 📄 Update from New Status Report PDF")
                st.caption("Upload an updated project status report to auto-extract and overwrite parameters")
                edit_pdf_key = f"edit_pdf_{project.id}"
                edit_uploader = st.file_uploader(
                    "Drop updated PDF here",
                    type=["pdf"],
                    key=edit_pdf_key,
                    help="AI will extract parameters and pre-fill the form below. You can review before saving.",
                )
                if edit_uploader is not None:
                    col_ext, col_clr = st.columns([3, 1])
                    with col_ext:
                        if st.button("🤖 Extract from PDF", key=f"extract_edit_{project.id}", use_container_width=True, type="primary"):
                            with st.spinner("Extracting parameters from updated PDF..."):
                                try:
                                    from agents.pdf_extraction_agent import extract_text_from_pdf, extract_project_params
                                    pdf_bytes_edit = edit_uploader.read()
                                    pdf_text_edit  = extract_text_from_pdf(pdf_bytes_edit)
                                    if not pdf_text_edit.strip():
                                        st.error("Could not extract text — PDF may be scanned/image-based.")
                                    else:
                                        extracted_edit = extract_project_params(pdf_text_edit)
                                        if extracted_edit:
                                            st.session_state[f"edit_extracted_{project.id}"] = extracted_edit
                                            st.success(f"✅ Extracted parameters — review and save below")
                                            st.rerun()
                                        else:
                                            st.error("AI could not extract parameters from this PDF.")
                                except Exception as ex:
                                    st.error(f"Extraction failed: {ex}")
                    with col_clr:
                        if st.button("🗑️ Clear", key=f"clr_edit_{project.id}", use_container_width=True):
                            st.session_state.pop(f"edit_extracted_{project.id}", None)
                            st.rerun()

                # Show extracted preview if available
                _edit_ext = st.session_state.get(f"edit_extracted_{project.id}", {})
                if _edit_ext:
                    st.markdown("##### 📋 Extracted — review before saving:")
                    _p1, _p2, _p3, _p4 = st.columns(4)
                    _p1.metric("Completion",     f"{_edit_ext.get('completion_pct', '—')}%")
                    _p2.metric("Delay (weeks)",  _edit_ext.get('schedule_delay_weeks', '—'))
                    _p3.metric("Payment",        _edit_ext.get('payment_status', '—'))
                    _p4.metric("Resources",      _edit_ext.get('resource_status', '—'))

                st.markdown("---")
                st.markdown("#### ✏️ Manual Parameters")

                # Helper: use extracted value if present, else current project value
                def _ev(field, current):
                    return _edit_ext.get(field, current) if _edit_ext else current

                with st.form("edit_form"):
                    e1, e2, e3 = st.columns(3)
                    with e1:
                        st.markdown("**📁 Basics**")
                        e_name     = st.text_input("Project Name", value=_ev("name", project.name))
                        e_sector   = st.selectbox("Sector", ["Technology","Finance","Healthcare","Retail","Logistics","Government","Education","Energy"], index=_safe_idx(["Technology","Finance","Healthcare","Retail","Logistics","Government","Education","Energy"], _ev("sector", project.sector)))
                        e_region   = st.selectbox("Region", ["Global","North America","Europe","Asia Pacific","Middle East","Latin America","Africa","South Asia"], index=_safe_idx(["Global","North America","Europe","Asia Pacific","Middle East","Latin America","Africa","South Asia"], _ev("region", project.region)))
                        e_budget   = st.number_input("Budget (USD)", min_value=10_000, value=int(_ev("budget", project.budget)), step=100_000)
                        e_timeline = st.number_input("Timeline (months)", min_value=1, max_value=120, value=int(_ev("timeline_months", project.timeline_months)))
                    with e2:
                        st.markdown("**⚠️ Risk Parameters**")
                        e_payment  = st.selectbox("Payment Status", ["ON_TRACK","DELAYED","AT_RISK","DEFAULT"], index=_safe_idx(["ON_TRACK","DELAYED","AT_RISK","DEFAULT"], _ev("payment_status", project.payment_status)))
                        e_resource = st.selectbox("Resource Status", ["STABLE","AT_RISK","CRITICAL"], index=_safe_idx(["STABLE","AT_RISK","CRITICAL"], _ev("resource_status", project.resource_status)))
                        e_delay    = st.number_input("Schedule Delay (weeks)", min_value=0, max_value=104, value=int(_ev("schedule_delay_weeks", project.schedule_delay_weeks)))
                        e_comp     = st.slider("Completion (%)", 0, 100, int(_ev("completion_pct", project.completion_pct)))
                        e_crit     = st.number_input("Critical Resources", min_value=0, value=int(_ev("critical_resources", project.critical_resources)))
                        e_resign   = st.number_input("Resignations This Month", min_value=0, value=int(_ev("resignations", project.resignations)))
                    with e3:
                        st.markdown("**📊 Quality**")
                        e_sat      = st.selectbox("Client Satisfaction", ["HIGH","MEDIUM","LOW","CRITICAL"], index=_safe_idx(["HIGH","MEDIUM","LOW","CRITICAL"], _ev("client_satisfaction", project.client_satisfaction)))
                        e_debt     = st.selectbox("Technical Debt", ["LOW","MEDIUM","HIGH","CRITICAL"], index=_safe_idx(["LOW","MEDIUM","HIGH","CRITICAL"], _ev("tech_debt", project.tech_debt)))
                        e_notes    = st.text_area("Notes", value=_ev("notes", project.notes), height=80)
                        e_rerun    = st.checkbox("Re-run analysis after saving", value=True)
                    save_btn = st.form_submit_button("💾 Save Changes", use_container_width=True)
                    if save_btn:
                        project.name                 = e_name.strip() or project.name
                        project.sector               = e_sector
                        project.region               = e_region
                        project.budget               = float(e_budget)
                        project.timeline_months      = int(e_timeline)
                        project.payment_status       = e_payment
                        project.resource_status      = e_resource
                        project.schedule_delay_weeks = int(e_delay)
                        project.completion_pct       = int(e_comp)
                        project.critical_resources   = int(e_crit)
                        project.resignations         = int(e_resign)
                        project.client_satisfaction  = e_sat
                        project.tech_debt            = e_debt
                        project.notes                = e_notes
                        project_store.update(project)
                        # Clear extracted state after saving
                        st.session_state.pop(f"edit_extracted_{project.id}", None)
                        st.success("✅ Project updated!")
                        if e_rerun:
                            run_analysis_background(project)
                        st.rerun()

# ══════════════════════════════════════════════════════════════
# TAB 3 — CHAT
# ══════════════════════════════════════════════════════════════
with t3:
    st.markdown("## 💬 AI Risk Manager Chat")
    st.caption("Ask about real-time risk status, mitigation strategies, or project health")
    projects = project_store.list_all()
    if not st.session_state.chat_history:
        st.markdown("**Quick questions:**")
        suggestions = [
            "What is the overall risk status of all projects?",
            "Which project needs immediate attention?",
            "How is inflation affecting our project budgets?",
            "What are the top mitigation priorities this week?",
            "Which projects have resource risks?",
            "Give me a payment status risk summary",
        ]
        cols = st.columns(3)
        for i, sug in enumerate(suggestions):
            if cols[i%3].button(sug[:38]+"...", key=f"s_{i}"):
                st.session_state.chat_history.append({"role":"user","content":sug})
                with st.spinner("Thinking..."):
                    reply = chat_agent(sug, [], projects, st.session_state.analyses, st.session_state.market_data)
                st.session_state.chat_history.append({"role":"assistant","content":reply})
                st.rerun()
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">👤 <b>You</b><br>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">🧠 <b>AI Risk Manager</b><br>{msg["content"]}</div>', unsafe_allow_html=True)
    ci, cs, cc = st.columns([5,1,1])
    user_input = ci.text_input("Ask...", key="chat_input", label_visibility="collapsed", placeholder="e.g. What is the risk status of all projects?")
    if cs.button("Send ↗", use_container_width=True) and user_input.strip():
        st.session_state.chat_history.append({"role":"user","content":user_input})
        with st.spinner("Analyzing..."):
            reply = chat_agent(user_input, st.session_state.chat_history[:-1], projects, st.session_state.analyses, st.session_state.market_data)
        st.session_state.chat_history.append({"role":"assistant","content":reply})
        st.rerun()
    if cc.button("Clear", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ══════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════
# TAB 4 — ADD PROJECT
# ══════════════════════════════════════════════════════════════
with t4:
    st.markdown("## ➕ Add New Project")

    # ── PDF Upload Section ────────────────────────────────────
    st.markdown("### 📄 Upload Project Status Report (PDF)")
    st.caption("Upload a PDF status report to auto-extract project parameters using AI")

    uploaded_pdf = st.file_uploader(
        "Drop your project status report PDF here",
        type=["pdf"],
        key="pdf_uploader",
        help="Supports any project status report format. AI will extract available parameters.",
    )

    if uploaded_pdf is not None:
        col_extract, col_clear = st.columns([3, 1])
        with col_extract:
            if st.button("🤖 Extract Parameters from PDF", use_container_width=True, type="primary"):
                with st.spinner("AI is reading your PDF and extracting project parameters..."):
                    try:
                        from agents.pdf_extraction_agent import extract_text_from_pdf, extract_project_params
                        pdf_bytes = uploaded_pdf.read()
                        pdf_text  = extract_text_from_pdf(pdf_bytes)
                        if not pdf_text.strip():
                            st.error("Could not extract text from PDF. The PDF may be scanned/image-based.")
                        else:
                            extracted = extract_project_params(pdf_text)
                            if extracted:
                                st.session_state.pdf_extracted = extracted
                                st.success(f"✅ Successfully extracted parameters for: **{extracted.get('name', 'Unknown')}**")
                                st.rerun()
                            else:
                                st.error("AI could not extract parameters. Try a different PDF.")
                    except ImportError as e:
                        st.error(f"Missing dependency: {e}. Run: pip install pypdf")
                    except Exception as e:
                        st.error(f"Extraction failed: {e}")
        with col_clear:
            if st.button("🗑️ Clear PDF", use_container_width=True):
                st.session_state.pdf_extracted = {}
                st.rerun()

    # Show extracted preview
    extracted = st.session_state.get("pdf_extracted", {})
    if extracted:
        st.markdown("#### 📋 Extracted Parameters Preview")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Project Name",    extracted.get("name", "—"))
        p2.metric("Completion",      f"{extracted.get('completion_pct', 0)}%")
        p3.metric("Schedule Delay",  f"{extracted.get('schedule_delay_weeks', 0)}w")
        p4.metric("Payment Status",  extracted.get("payment_status", "—"))
        p5, p6, p7, p8 = st.columns(4)
        p5.metric("Sector",          extracted.get("sector", "—"))
        p6.metric("Region",          extracted.get("region", "—"))
        p7.metric("Resource Status", extracted.get("resource_status", "—"))
        p8.metric("Client Sat.",     extracted.get("client_satisfaction", "—"))
        if extracted.get("notes"):
            st.info(f"**Notes extracted:** {extracted['notes'][:200]}")
        st.caption("👇 Review and adjust parameters below before adding")

    st.markdown("---")
    st.markdown("### ✏️ Project Parameters")
    st.caption("Fields are pre-filled from PDF if uploaded, or enter manually")

    # Pre-fill defaults from extracted or empty
    def _get(field, default):
        return extracted.get(field, default) if extracted else default

    with st.form("add_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**📁 Basics**")
            name     = st.text_input("Project Name *",
                value=_get("name", ""),
                placeholder="e.g. ERP Cloud Migration")
            sector   = st.selectbox("Sector",
                ["Technology","Finance","Healthcare","Retail","Logistics","Government","Education","Energy"],
                index=_safe_idx(["Technology","Finance","Healthcare","Retail","Logistics","Government","Education","Energy"], _get("sector","Technology")))
            region   = st.selectbox("Region",
                ["Global","North America","Europe","Asia Pacific","Middle East","Latin America","Africa","South Asia"],
                index=_safe_idx(["Global","North America","Europe","Asia Pacific","Middle East","Latin America","Africa","South Asia"], _get("region","Global")))
            budget   = st.number_input("Budget (USD)",
                min_value=10_000, value=int(_get("budget", 1_000_000)), step=100_000)
            timeline = st.number_input("Timeline (months)",
                min_value=1, max_value=120, value=int(_get("timeline_months", 12)))
        with c2:
            st.markdown("**⚠️ Risk Parameters**")
            payment_status  = st.selectbox("Payment Status",
                ["ON_TRACK","DELAYED","AT_RISK","DEFAULT"],
                index=_safe_idx(["ON_TRACK","DELAYED","AT_RISK","DEFAULT"], _get("payment_status","ON_TRACK")))
            resource_status = st.selectbox("Resource Status",
                ["STABLE","AT_RISK","CRITICAL"],
                index=_safe_idx(["STABLE","AT_RISK","CRITICAL"], _get("resource_status","STABLE")))
            delay           = st.number_input("Schedule Delay (weeks)",
                min_value=0, max_value=104, value=int(_get("schedule_delay_weeks", 0)))
            completion      = st.slider("Completion (%)",
                0, 100, int(_get("completion_pct", 0)))
            critical_res    = st.number_input("Critical Resources",
                min_value=0, value=int(_get("critical_resources", 3)))
            resignations    = st.number_input("Resignations This Month",
                min_value=0, value=int(_get("resignations", 0)))
        with c3:
            st.markdown("**📊 Quality**")
            client_sat = st.selectbox("Client Satisfaction",
                ["HIGH","MEDIUM","LOW","CRITICAL"],
                index=_safe_idx(["HIGH","MEDIUM","LOW","CRITICAL"], _get("client_satisfaction","HIGH")))
            tech_debt  = st.selectbox("Technical Debt",
                ["LOW","MEDIUM","HIGH","CRITICAL"],
                index=_safe_idx(["LOW","MEDIUM","HIGH","CRITICAL"], _get("tech_debt","LOW")))
            notes      = st.text_area("Notes", value=_get("notes",""), height=100)
            run_now    = st.checkbox("Run analysis immediately", value=True)

        submitted = st.form_submit_button("🚀 ADD PROJECT", use_container_width=True)
        if submitted:
            if not name.strip():
                st.error("Project name is required.")
            else:
                p = ProjectModel(
                    name=name.strip(), sector=sector, region=region,
                    budget=float(budget), timeline_months=int(timeline),
                    completion_pct=int(completion), schedule_delay_weeks=int(delay),
                    payment_status=payment_status, resource_status=resource_status,
                    critical_resources=int(critical_res), resignations=int(resignations),
                    client_satisfaction=client_sat, tech_debt=tech_debt, notes=notes,
                )
                project_store.add(p)
                st.session_state.selected_id = p.id
                st.session_state.pdf_extracted = {}
                st.success(f"✅ '{p.name}' added!")
                if run_now:
                    run_analysis_background(p)
                st.rerun()


# TAB 5 — PORTFOLIO
# ══════════════════════════════════════════════════════════════
with t5:
    st.markdown("## 📋 Portfolio Risk Overview")

    if st.session_state.analyze_all_status:
        st.success(st.session_state.analyze_all_status)
    elif st.session_state.monitor_running:
        st.info("⏳ Analyzing all projects in background... click **🔄 Refresh Results** in sidebar to update.")

    projects = project_store.list_all()
    if not projects:
        st.info("No projects yet.")
    else:
        total_budget   = sum(p.budget for p in projects)
        critical_count = sum(1 for p in projects if (st.session_state.analyses.get(p.id,{}).get("overallRiskLevel") or p.last_risk_level) == "CRITICAL")
        high_count     = sum(1 for p in projects if (st.session_state.analyses.get(p.id,{}).get("overallRiskLevel") or p.last_risk_level) == "HIGH")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Projects",  len(projects))
        m2.metric("Critical Alerts", critical_count, delta=f"+{critical_count}" if critical_count else None, delta_color="inverse")
        m3.metric("High Risk",       high_count)
        m4.metric("Total Budget",    f"${total_budget/1e6:.1f}M")
        st.markdown("---")

        rows = []
        for p in projects:
            a     = st.session_state.analyses.get(p.id,{})
            level = a.get("overallRiskLevel") or p.last_risk_level or "—"
            score = a.get("overallRiskScore") or p.last_risk_score or p.risk_hint()
            rows.append({"Project": p.name, "Sector": p.sector, "Region": p.region, "Budget($M)": round(p.budget/1e6,2), "Completion(%)": p.completion_pct, "Delay(wks)": p.schedule_delay_weeks, "Payment": p.payment_status, "Resources": p.resource_status, "Risk Level": level, "Score": score})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, height=300, column_config={"Completion(%)": st.column_config.ProgressColumn(min_value=0, max_value=100), "Score": st.column_config.ProgressColumn(min_value=0, max_value=100)})

        cl, cr = st.columns(2)
        with cl:
            lc  = df["Risk Level"].value_counts()
            fig = go.Figure(go.Pie(labels=lc.index, values=lc.values, hole=0.4, marker_colors=[RISK_COLORS.get(l,"#64748b") for l in lc.index], textfont=dict(size=11,family="JetBrains Mono")))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False, height=260, margin=dict(l=0,r=0,t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)
        with cr:
            fig2 = go.Figure(go.Bar(x=df["Project"], y=df["Score"], marker_color=[RISK_COLORS.get(l,"#64748b") for l in df["Risk Level"]], text=df["Score"], textposition="inside", textfont=dict(size=10,color="#060a12",family="JetBrains Mono")))
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", height=260, margin=dict(l=0,r=0,t=10,b=40), xaxis=dict(tickfont=dict(size=9,color="#475569")), yaxis=dict(range=[0,100],gridcolor="rgba(255,255,255,0.05)",tickfont=dict(size=9,color="#475569")))
            st.plotly_chart(fig2, use_container_width=True)

        if st.button("🔬 Analyze All Projects", disabled=bool(st.session_state.monitor_running or st.session_state.is_analyzing)):
            _ts_set("analyze_all_status", "")
            run_all_background(projects)
            st.rerun()
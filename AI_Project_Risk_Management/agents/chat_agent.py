"""
agents/chat_agent.py
─────────────────────────────────
Conversational Risk Manager Bot
─────────────────────────────────
Allows project managers and leadership to chat with the
AI system to get real-time risk status of one or multiple
projects in natural language.

Uses:
  - Direct Ollama LLM call (no CrewAI overhead for chat)
  - Full portfolio context injection
  - ChromaDB RAG for knowledge-enhanced answers
  - World Bank market data context
"""
import logging
from datetime import datetime
from typing import Optional

from utils.llm_provider import get_llm_raw
from utils.project_store import ProjectModel
from tools.vector_store import vector_store

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the AI Project Risk Manager for an IT organization.
You have real-time access to:
- Live project data (completion, payment status, resource risks, schedule delays)
- World Bank macroeconomic indicators (GDP, inflation, unemployment)
- Historical risk analysis reports stored in ChromaDB
- A curated IT risk knowledge base

Your responsibilities:
- Answer questions about project risk status clearly and concisely
- Provide data-driven, actionable recommendations
- Alert immediately about CRITICAL risks
- Support project managers AND leadership (non-technical)
- Compare risks across multiple projects when asked

Guidelines:
- Be direct and professional
- Always back statements with data from the context provided
- For CRITICAL risks, always lead with the alert
- Keep responses under 250 words unless detail is specifically requested
- Use bullet points for lists of risks or actions"""


def _build_portfolio_context(projects: list, analyses: dict) -> str:
    if not projects:
        return "No projects currently monitored."
    lines = ["=== CURRENT PROJECT PORTFOLIO ==="]
    for p in projects:
        analysis  = analyses.get(p.id, {})
        risk_level = analysis.get("overallRiskLevel") or p.last_risk_level or "NOT ANALYZED"
        risk_score = analysis.get("overallRiskScore") or p.last_risk_score or p.risk_hint()
        lines.append(f"""
Project: {p.name}
  Sector: {p.sector} | Region: {p.region} | Budget: ${p.budget:,.0f}
  Completion: {p.completion_pct}% | Delay: {p.schedule_delay_weeks} weeks
  Payment: {p.payment_status} | Resources: {p.resource_status}
  Resignations: {p.resignations} | Client Satisfaction: {p.client_satisfaction}
  Tech Debt: {p.tech_debt}
  Risk Level: {risk_level} ({risk_score}/100)""")
        if analysis.get("executiveSummary"):
            lines.append(f"  Summary: {analysis['executiveSummary']}")
        if analysis.get("topRisks"):
            top = ", ".join(r["risk"] for r in analysis["topRisks"][:2])
            lines.append(f"  Top Risks: {top}")
    return "\n".join(lines)


def _build_market_context(market_data: Optional[dict]) -> str:
    if not market_data:
        return ""
    lines = ["\n=== LIVE MARKET DATA (World Bank) ==="]
    for entry in market_data.get("indicators", {}).values():
        if entry.get("value") is not None:
            lines.append(f"  {entry['label']}: {entry['value']} ({entry.get('year','')})")
    for sig in market_data.get("signals", []):
        lines.append(f"  ⚡ {sig['severity']} SIGNAL: {sig['signal']} — {sig['detail']}")
    return "\n".join(lines)


def chat(
    user_message: str,
    history: list[dict],
    projects: list[ProjectModel],
    analyses: dict,
    market_data: Optional[dict] = None,
) -> str:
    """
    Process a user message and return the AI response.

    Args:
        user_message: User's question
        history:      Conversation history [{"role": "user"|"assistant", "content": str}]
        projects:     All monitored projects
        analyses:     Dict of project_id -> analysis result
        market_data:  Latest market data (optional)

    Returns:
        AI response string
    """
    # RAG: retrieve relevant knowledge for this query
    rag_docs = vector_store.query(user_message, n=2)
    rag_text = ""
    if rag_docs:
        rag_text = "\n=== RELEVANT KNOWLEDGE BASE ===\n" + "\n".join(
            f"  [{d['category'].upper()}] {d['text']}" for d in rag_docs
        )

    portfolio_ctx = _build_portfolio_context(projects, analyses)
    market_ctx    = _build_market_context(market_data)

    system = f"""{SYSTEM_PROMPT}

{portfolio_ctx}
{market_ctx}
{rag_text}

Current Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}
Total Projects: {len(projects)}
"""

    # Build conversation history (last 6 turns)
    history_text = ""
    for msg in history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n\n"

    prompt = f"{history_text}User: {user_message}\n\nAssistant:"
    return get_llm_raw(prompt, system=system)

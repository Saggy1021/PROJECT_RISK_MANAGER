"""
agents/crew_manager.py
─────────────────────────────────
Project Risk Manager (Orchestrator)
─────────────────────────────────
Coordinates the full CrewAI multi-agent pipeline:

  1. Market Analysis Agent  ──► World Bank API
  2. Project Status Agent   ──► Project params + ChromaDB RAG
  3. Risk Scoring Agent     ──► Synthesizes agents 1 & 2
  4. Reporting Agent        ──► Final report from all agents

Uses CrewAI sequential process — each agent receives
context from the previous agents' outputs.
"""
import json
import logging
from datetime import datetime
from typing import Callable, Optional

from crewai import Crew, Process

from agents.market_analysis_agent import create_market_agent, create_market_task
from agents.project_status_agent import create_project_agent, create_project_task
from agents.risk_scoring_agent import create_risk_agent, create_risk_task
from agents.reporting_agent import create_reporting_agent, create_reporting_task
from tools.world_bank_tool import fetch_all_market_indicators
from tools.vector_store import vector_store
from utils.project_store import ProjectModel

logger = logging.getLogger(__name__)


def _safe_parse_json(text) -> dict:
    """Safely extract JSON from agent output text."""
    if hasattr(text, "raw"):
        text = text.raw
    if hasattr(text, "output"):
        text = text.output
    text = str(text).strip()
    # Remove markdown fences
    if "```" in text:
        lines = text.split("\n")
        text = "\n".join(l for l in lines if not l.strip().startswith("```"))
    # Find JSON boundaries
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    logger.warning(f"Could not parse JSON from agent output: {text[:200]}")
    return {}


def run_crew_pipeline(
    project: ProjectModel,
    log_callback: Optional[Callable[[str, str, str], None]] = None,
) -> dict:
    """
    Run the full CrewAI multi-agent risk analysis pipeline.

    Args:
        project:      ProjectModel to analyze
        log_callback: Optional fn(agent_id, message, type) for real-time UI logs

    Returns:
        Complete risk analysis result dict
    """

    def log(agent_id: str, msg: str, t: str = "info"):
        logger.info(f"[{agent_id.upper()}] {msg}")
        if log_callback:
            log_callback(agent_id, msg, t)

    log("manager", f"Starting CrewAI pipeline for: {project.name}", "start")

    # ── Step 1: Fetch World Bank market data ─────────────────────────────────
    log("market", "Connecting to World Bank API for live indicators...", "info")
    market_data = fetch_all_market_indicators()
    log("market", f"Retrieved {market_data['available_count']} market indicators", "data")
    for sig in market_data.get("signals", []):
        log("market", f"Signal detected: {sig['signal']} ({sig['severity']})", "data")

    # ── Step 2: Fetch RAG context from ChromaDB ───────────────────────────────
    log("manager", "Querying ChromaDB knowledge base for relevant risk patterns...", "info")
    rag_context = vector_store.get_rag_context(project.model_dump())
    log("manager", "RAG context retrieved from ChromaDB", "info")

    project_text = project.to_text()

    # ── Step 3: Create all agents ─────────────────────────────────────────────
    log("manager", "Initializing CrewAI agents...", "info")
    market_agent    = create_market_agent()
    project_agent   = create_project_agent()
    risk_agent      = create_risk_agent()
    reporting_agent = create_reporting_agent()
    log("manager", "All 4 agents initialized", "info")

    # ── Step 4: Create tasks ──────────────────────────────────────────────────
    market_task    = create_market_task(market_agent, project_text, market_data)
    project_task   = create_project_task(project_agent, project_text, rag_context)

    # Risk and reporting tasks need placeholder context initially
    # They will get actual context from crew sequential execution
    risk_task      = create_risk_task(risk_agent, project_text, "See market agent output above", "See project agent output above")
    reporting_task = create_reporting_task(reporting_agent, project_text, "See market agent output", "See project agent output", "See risk agent output")

    # ── Step 5: Run the crew ──────────────────────────────────────────────────
    log("market",    "Market Analysis Agent starting...", "info")
    log("project",   "Project Status Agent queued...", "info")
    log("risk",      "Risk Scoring Agent queued...", "info")
    log("reporting", "Reporting Agent queued...", "info")

    crew = Crew(
        agents=[market_agent, project_agent, risk_agent, reporting_agent],
        tasks=[market_task, project_task, risk_task, reporting_task],
        process=Process.sequential,
        verbose=True,
    )

    try:
        crew_output = crew.kickoff()
        log("manager", "CrewAI pipeline execution complete", "result")
    except Exception as e:
        logger.error(f"Crew execution error: {e}")
        log("manager", f"Pipeline error: {e}", "error")
        raise

# ── Step 6: Parse agent outputs ───────────────────────────────────────────

    def _get_raw(task_output):
        """Extract raw string output from CrewAI TaskOutput object."""
        # Handle TaskOutput.result method (bound method needs calling)
        result_method = getattr(task_output, 'result', None)
        if callable(result_method):
            return result_method()
        if hasattr(task_output, "raw"):
            return task_output.raw
        if hasattr(task_output, "output"):
            return task_output.output
        return str(task_output)

    log("reporting", "Parsing agent outputs...", "info")

    market_result    = _safe_parse_json(_get_raw(market_task.output))
    project_result   = _safe_parse_json(_get_raw(project_task.output))
    risk_result      = _safe_parse_json(_get_raw(risk_task.output))
    reporting_result = _safe_parse_json(_get_raw(reporting_task.output))

    log("market",    f"Market risk: {market_result.get('riskLevel','?')} ({market_result.get('riskScore','?')}/100)", "result")
    log("project",   f"Project risk: {project_result.get('riskLevel','?')} ({project_result.get('riskScore','?')}/100)", "result")
    log("risk",      f"Composite risk: {risk_result.get('riskLevel','?')} ({risk_result.get('riskScore','?')}/100)", "result")
    log("reporting", f"Final report: {reporting_result.get('overallRiskLevel','?')} ({reporting_result.get('overallRiskScore','?')}/100)", "result")

    # ── Step 7: Store report in ChromaDB ──────────────────────────────────────
    summary = (
        f"Project: {project.name} | Risk: {reporting_result.get('overallRiskLevel','?')} "
        f"({reporting_result.get('overallRiskScore','?')}/100) | "
        f"{reporting_result.get('executiveSummary','')}"
    )
    vector_store.store_report(
        project_id=project.id,
        project_name=project.name,
        risk_level=reporting_result.get('overallRiskLevel','?'),
        risk_score=reporting_result.get('overallRiskScore', 50),
        summary=summary,
        full_analysis=reporting_result,
    )
    log("manager", "Risk report stored in ChromaDB + Supabase for future RAG retrieval", "info")

    log("manager", f"Analysis complete for '{project.name}'", "result")

    return {
        "project_id":           project.id,
        "project_name":         project.name,
        "analyzed_at":          datetime.utcnow().isoformat(),
        "pipeline":             "crewai",
        "agents": {
            "market":    market_result,
            "project":   project_result,
            "risk":      risk_result,
            "reporting": reporting_result,
        },
        "overallRiskScore":      reporting_result.get("overallRiskScore", risk_result.get("riskScore", 50)),
        "overallRiskLevel":      reporting_result.get("overallRiskLevel", risk_result.get("riskLevel", "HIGH")),
        "executiveSummary":      reporting_result.get("executiveSummary", ""),
        "topRisks":              reporting_result.get("topRisks", []),
        "mitigationStrategies":  reporting_result.get("mitigationStrategies", []),
        "kpis":                  reporting_result.get("kpis", []),
        "recommendations":       reporting_result.get("recommendations", []),
        "marketData":            market_data,
    }
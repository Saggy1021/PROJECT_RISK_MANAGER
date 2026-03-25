"""
agents/project_status_agent.py
─────────────────────────────────
Project Status Tracking Agent
─────────────────────────────────
Responsibilities:
  - Monitors internal project health metrics
  - Tracks resource availability, resignations, schedule delays
  - Monitors payment status and client satisfaction
  - Uses ChromaDB RAG for similar risk pattern retrieval
  - Raises alerts on threshold breaches
"""
import logging
from crewai import Agent, Task
from utils.llm_provider import get_llm

logger = logging.getLogger(__name__)


def create_project_agent() -> Agent:
    """Create and return the Project Status Tracking CrewAI Agent."""
    llm = get_llm()
    return Agent(
        role="Project Status Tracking Agent",
        goal=(
            "Monitor internal project health signals and identify risks from resource "
            "availability, payment status, schedule delays, client satisfaction, and "
            "technical debt. Use historical risk patterns to provide early warnings."
        ),
        backstory=(
            "You are a senior IT PMO specialist with 12 years of experience managing "
            "large-scale technology projects. You specialize in early risk detection "
            "through project health monitoring and have a track record of preventing "
            "project failures through proactive intervention."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_project_task(agent: Agent, project_text: str, rag_context: str) -> Task:
    """Create the Project Status Tracking Task."""
    description = f"""
Analyze the following project parameters and identify all internal risks.

{project_text}

RELEVANT RISK KNOWLEDGE BASE (from ChromaDB):
{rag_context}

Your analysis must cover:
1. Schedule health — is the delay critical? What is the projected final overrun?
2. Resource health — impact of resignations, critical resource coverage
3. Financial health — payment status implications for project continuity
4. Delivery health — likelihood of meeting original commitments
5. Client relationship — satisfaction level and contract risk

Return your response as a JSON object with these exact fields:
{{
  "findings": "<3-4 sentence project status analysis>",
  "riskScore": <number 0-100>,
  "riskLevel": "<CRITICAL|HIGH|MEDIUM|LOW>",
  "alerts": [
    "<specific alert 1>",
    "<specific alert 2>",
    "<specific alert 3>"
  ],
  "healthIndicators": {{
    "scheduleHealth": "<ON_TRACK|AT_RISK|CRITICAL>",
    "teamHealth": "<STABLE|AT_RISK|CRITICAL>",
    "financialHealth": "<HEALTHY|AT_RISK|CRITICAL>",
    "deliveryHealth": "<ON_TRACK|AT_RISK|CRITICAL>"
  }}
}}

Return ONLY the JSON object, no extra text.
"""
    return Task(
        description=description,
        agent=agent,
        expected_output="JSON object with project status analysis including findings, riskScore, riskLevel, alerts, healthIndicators",
    )

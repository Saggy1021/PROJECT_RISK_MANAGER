"""
agents/risk_scoring_agent.py
─────────────────────────────────
Risk Scoring Agent
─────────────────────────────────
Responsibilities:
  - Receives outputs from Market and Project agents
  - Computes multi-dimensional risk scores (6 dimensions)
  - Calculates composite weighted risk score
  - Assesses transaction, investment, and operational risks
  - Returns structured risk scoring breakdown
"""
import logging
from crewai import Agent, Task
from utils.llm_provider import get_llm

logger = logging.getLogger(__name__)


def create_risk_agent() -> Agent:
    """Create and return the Risk Scoring CrewAI Agent."""
    llm = get_llm()
    return Agent(
        role="Risk Scoring Agent",
        goal=(
            "Compute precise multi-dimensional risk scores by synthesizing market analysis "
            "and project status data. Score risks across Financial, Schedule, Resource, "
            "Technical, Market, and Delivery dimensions. Calculate a composite weighted "
            "risk score and classify overall project risk level."
        ),
        backstory=(
            "You are a quantitative risk analyst with expertise in IT project risk modeling. "
            "You have developed risk scoring frameworks used by Fortune 500 companies. "
            "You excel at synthesizing multiple data sources into precise, actionable "
            "risk scores that drive executive decision-making."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_risk_task(agent: Agent, project_text: str, market_output: str, project_output: str) -> Task:
    """Create the Risk Scoring Task."""
    description = f"""
Compute comprehensive multi-dimensional risk scores using the market and project data below.

PROJECT DATA:
{project_text}

MARKET ANALYSIS AGENT OUTPUT:
{market_output}

PROJECT STATUS AGENT OUTPUT:
{project_output}

Score each of the 6 risk dimensions (0-100) with rationale:
- Financial Risk: budget exposure, payment issues, cost overrun probability
- Schedule Risk: delay severity, cascading impact, recovery feasibility
- Resource Risk: resignation impact, talent shortage, knowledge gaps
- Technical Risk: tech debt burden, architecture risks, quality issues
- Market Risk: economic conditions, sector headwinds, currency exposure
- Delivery Risk: overall probability of on-time, on-budget delivery

Composite score = weighted average using these FIXED weights:
- Financial Risk:  25%  (budget exposure, payment issues)
- Schedule Risk:   20%  (delay severity, recovery feasibility)
- Resource Risk:   20%  (resignations, talent shortage)
- Technical Risk:  15%  (tech debt, architecture risks)
- Delivery Risk:   12%  (on-time, on-budget probability)
- Market Risk:      8%  (economic conditions, sector headwinds)

Formula: composite = (Financial*0.25 + Schedule*0.20 + Resource*0.20 + Technical*0.15 + Delivery*0.12 + Market*0.08)
Round to nearest integer. You MUST follow these weights exactly.

Return your response as a JSON object with these exact fields:
{{
  "findings": "<2-3 sentence composite risk assessment>",
  "riskScore": <composite score 0-100>,
  "riskLevel": "<CRITICAL|HIGH|MEDIUM|LOW>",
  "dimensions": [
    {{
      "name": "Financial Risk",
      "score": <0-100>,
      "level": "<CRITICAL|HIGH|MEDIUM|LOW>",
      "rationale": "<one sentence explanation>"
    }},
    {{
      "name": "Schedule Risk",
      "score": <0-100>,
      "level": "<CRITICAL|HIGH|MEDIUM|LOW>",
      "rationale": "<one sentence explanation>"
    }},
    {{
      "name": "Resource Risk",
      "score": <0-100>,
      "level": "<CRITICAL|HIGH|MEDIUM|LOW>",
      "rationale": "<one sentence explanation>"
    }},
    {{
      "name": "Technical Risk",
      "score": <0-100>,
      "level": "<CRITICAL|HIGH|MEDIUM|LOW>",
      "rationale": "<one sentence explanation>"
    }},
    {{
      "name": "Market Risk",
      "score": <0-100>,
      "level": "<CRITICAL|HIGH|MEDIUM|LOW>",
      "rationale": "<one sentence explanation>"
    }},
    {{
      "name": "Delivery Risk",
      "score": <0-100>,
      "level": "<CRITICAL|HIGH|MEDIUM|LOW>",
      "rationale": "<one sentence explanation>"
    }}
  ]
}}

Return ONLY the JSON object, no extra text.
"""
    return Task(
        description=description,
        agent=agent,
        expected_output="JSON object with risk scoring including findings, riskScore, riskLevel, and 6 dimensions",
    )

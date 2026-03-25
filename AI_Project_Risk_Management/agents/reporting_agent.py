"""
agents/reporting_agent.py
─────────────────────────────────
Reporting Agent
─────────────────────────────────
Responsibilities:
  - Synthesizes all agent outputs into final risk report
  - Generates executive summary for leadership
  - Produces prioritized mitigation strategies
  - Calculates KPIs and project health metrics
  - Triggers alerts for critical risks
  - Stores report in ChromaDB for future reference
"""
import logging
from crewai import Agent, Task
from utils.llm_provider import get_llm

logger = logging.getLogger(__name__)


def create_reporting_agent() -> Agent:
    """Create and return the Reporting CrewAI Agent."""
    llm = get_llm()
    return Agent(
        role="Reporting Agent",
        goal=(
            "Synthesize all agent outputs into a comprehensive, actionable risk report "
            "for IT project leadership. Generate clear executive summaries, prioritized "
            "mitigation strategies, and KPI dashboards that drive immediate decision-making."
        ),
        backstory=(
            "You are an executive risk advisor who has briefed C-suite executives at "
            "top technology companies for 20 years. You translate complex multi-dimensional "
            "risk data into clear, concise reports that non-technical leaders can act on. "
            "Your mitigation strategies are always specific, owned, and time-bound."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_reporting_task(
    agent: Agent,
    project_text: str,
    market_output: str,
    project_output: str,
    risk_output: str,
) -> Task:
    """Create the Reporting Task."""
    description = f"""
Generate the final comprehensive risk report by synthesizing all agent outputs below.

PROJECT:
{project_text}

MARKET ANALYSIS AGENT OUTPUT:
{market_output}

PROJECT STATUS AGENT OUTPUT:
{project_output}

RISK SCORING AGENT OUTPUT:
{risk_output}

Your final report must include:
1. Executive summary (3 sentences max — for C-suite)
2. Top 3 risks with impact and probability
3. 5 mitigation strategies (2 IMMEDIATE, 2 SHORT_TERM, 1 LONG_TERM)
4. 5 KPIs with current values and trends
5. 3 strategic recommendations

Return your response as a JSON object with these exact fields:
{{
  "overallRiskScore": <0-100>,
  "overallRiskLevel": "<CRITICAL|HIGH|MEDIUM|LOW>",
  "executiveSummary": "<3 sentence summary for leadership>",
  "topRisks": [
    {{
      "risk": "<risk title>",
      "impact": "<CRITICAL|HIGH|MEDIUM>",
      "probability": "<X%>",
      "description": "<2 sentence description>"
    }},
    {{
      "risk": "<risk title>",
      "impact": "<CRITICAL|HIGH|MEDIUM>",
      "probability": "<X%>",
      "description": "<2 sentence description>"
    }},
    {{
      "risk": "<risk title>",
      "impact": "<CRITICAL|HIGH|MEDIUM>",
      "probability": "<X%>",
      "description": "<2 sentence description>"
    }}
  ],
  "mitigationStrategies": [
    {{
      "priority": "IMMEDIATE",
      "action": "<specific action>",
      "owner": "<role responsible>",
      "timeline": "<48h or 72h>",
      "expectedImpact": "<what this achieves>"
    }},
    {{
      "priority": "IMMEDIATE",
      "action": "<specific action>",
      "owner": "<role responsible>",
      "timeline": "<48h or 1 week>",
      "expectedImpact": "<what this achieves>"
    }},
    {{
      "priority": "SHORT_TERM",
      "action": "<specific action>",
      "owner": "<role responsible>",
      "timeline": "<1-2 weeks>",
      "expectedImpact": "<what this achieves>"
    }},
    {{
      "priority": "SHORT_TERM",
      "action": "<specific action>",
      "owner": "<role responsible>",
      "timeline": "<2-4 weeks>",
      "expectedImpact": "<what this achieves>"
    }},
    {{
      "priority": "LONG_TERM",
      "action": "<specific action>",
      "owner": "<role responsible>",
      "timeline": "<30-90 days>",
      "expectedImpact": "<what this achieves>"
    }}
  ],
  "kpis": [
    {{"metric": "Budget At Risk",        "value": "<$X or X%>", "trend": "UP"}},
    {{"metric": "Schedule Confidence",   "value": "<X%>",       "trend": "DOWN"}},
    {{"metric": "Team Stability Index",  "value": "<X/100>",    "trend": "DOWN"}},
    {{"metric": "Delivery Probability",  "value": "<X%>",       "trend": "STABLE"}},
    {{"metric": "Client Risk Score",     "value": "<X/100>",    "trend": "UP"}}
  ],
  "recommendations": [
    "<strategic recommendation 1>",
    "<strategic recommendation 2>",
    "<strategic recommendation 3>"
  ]
}}

Return ONLY the JSON object, no extra text.
"""
    return Task(
        description=description,
        agent=agent,
        expected_output="Complete JSON risk report with overallRiskScore, overallRiskLevel, executiveSummary, topRisks, mitigationStrategies, kpis, recommendations",
    )

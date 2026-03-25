"""
agents/market_analysis_agent.py
─────────────────────────────────
Market Analysis Agent
─────────────────────────────────
Responsibilities:
  - Fetches live World Bank macroeconomic data
  - Analyzes market trends affecting the IT project
  - Identifies financial and market risk signals
  - Returns structured market risk assessment
"""
import logging
from crewai import Agent, Task
from utils.llm_provider import get_llm
from tools.world_bank_tool import fetch_all_market_indicators, format_market_summary

logger = logging.getLogger(__name__)


def create_market_agent() -> Agent:
    """Create and return the Market Analysis CrewAI Agent."""
    llm = get_llm()
    return Agent(
        role="Market Analysis Agent",
        goal=(
            "Analyze real-time macroeconomic indicators from World Bank and assess "
            "their impact on IT project risk. Identify inflation, GDP, unemployment, "
            "and market volatility risks that could affect project budgets and resources."
        ),
        backstory=(
            "You are a senior financial analyst specializing in technology sector economics. "
            "You have 15 years of experience correlating macroeconomic trends with IT project "
            "outcomes. You use World Bank data to provide data-driven market risk assessments."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_market_task(agent: Agent, project_text: str, market_data: dict) -> Task:
    """Create the Market Analysis Task."""
    market_summary = format_market_summary(market_data)

    description = f"""
Analyze the following macroeconomic market data and assess its impact on the IT project below.

{market_summary}

{project_text}

Your analysis must cover:
1. How current GDP growth affects IT investment and client budgets
2. How inflation impacts IT labor costs and project budgets
3. How unemployment rate affects talent availability and retention
4. Overall market risk level for this project

Return your response as a JSON object with these exact fields:
{{
  "findings": "<3-4 sentence market analysis>",
  "riskScore": <number 0-100>,
  "riskLevel": "<CRITICAL|HIGH|MEDIUM|LOW>",
  "keyInsights": ["<insight1>", "<insight2>", "<insight3>"],
  "marketRiskFactors": ["<factor1>", "<factor2>"]
}}

Return ONLY the JSON object, no extra text.
"""
    return Task(
        description=description,
        agent=agent,
        expected_output="JSON object with market risk analysis including findings, riskScore, riskLevel, keyInsights, marketRiskFactors",
    )

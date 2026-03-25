"""
tools/world_bank_tool.py
Fetches live macroeconomic data from the World Bank free API.
"""
import requests
import logging
from datetime import datetime
from config import WORLD_BANK_BASE_URL, WORLD_BANK_INDICATORS, WORLD_BANK_COUNTRY

logger = logging.getLogger(__name__)


def fetch_indicator(indicator: str, country: str = WORLD_BANK_COUNTRY) -> dict:
    """Fetch a single World Bank indicator. Returns latest value."""
    url = f"{WORLD_BANK_BASE_URL}/country/{country}/indicator/{indicator}"
    try:
        resp = requests.get(url, params={"format": "json", "mrv": 3, "per_page": 3}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if len(data) < 2 or not data[1]:
            return {}
        values = [r for r in data[1] if r.get("value") is not None]
        if not values:
            return {}
        latest = values[0]
        return {
            "indicator": indicator,
            "label":     WORLD_BANK_INDICATORS.get(indicator, indicator),
            "year":      latest.get("date", "N/A"),
            "value":     round(float(latest["value"]), 2),
        }
    except Exception as e:
        logger.warning(f"World Bank API error for {indicator}: {e}")
        return {}


def fetch_all_market_indicators(country: str = WORLD_BANK_COUNTRY) -> dict:
    """Fetch all configured indicators and compute risk signals."""
    results = {}
    for code, label in WORLD_BANK_INDICATORS.items():
        data = fetch_indicator(code, country)
        results[code] = data if data else {"indicator": code, "label": label, "value": None, "year": "N/A"}

    # Risk signals
    signals = []
    gdp = results.get("NY.GDP.MKTP.KD.ZG", {}).get("value")
    if gdp is not None and gdp < 0:
        signals.append({"signal": "RECESSION_RISK", "severity": "CRITICAL", "detail": f"GDP at {gdp}%"})
    inflation = results.get("FP.CPI.TOTL.ZG", {}).get("value")
    if inflation is not None and inflation > 6:
        signals.append({"signal": "HIGH_INFLATION", "severity": "HIGH", "detail": f"Inflation at {inflation}%"})
    unem = results.get("SL.UEM.TOTL.ZS", {}).get("value")
    if unem is not None and unem < 4:
        signals.append({"signal": "TALENT_SHORTAGE", "severity": "HIGH", "detail": f"Unemployment at {unem}% — tight talent market"})

    return {
        "indicators":      results,
        "signals":         signals,
        "fetched_at":      datetime.utcnow().isoformat(),
        "available_count": sum(1 for v in results.values() if v.get("value") is not None),
    }


def format_market_summary(market: dict) -> str:
    """Return a plain-text summary for LLM prompts."""
    lines = ["=== WORLD BANK LIVE MARKET DATA ==="]
    for entry in market.get("indicators", {}).values():
        val = entry.get("value")
        if val is not None:
            lines.append(f"  {entry['label']}: {val} ({entry.get('year','')})")
        else:
            lines.append(f"  {entry['label']}: Unavailable")
    for sig in market.get("signals", []):
        lines.append(f"  [SIGNAL] {sig['severity']} — {sig['signal']}: {sig['detail']}")
    return "\n".join(lines)

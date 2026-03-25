"""
agents/pdf_extraction_agent.py
Extracts project parameters from uploaded PDF status reports
using LLM-powered extraction.
"""
import logging
import json
import re

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract raw text from PDF bytes using pypdf."""
    try:
        import pypdf
        from io import BytesIO
        reader = pypdf.PdfReader(BytesIO(pdf_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except ImportError:
        try:
            import pdfplumber
            from io import BytesIO
            with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                text = ""
                for page in pdf.pages:
                    text += (page.extract_text() or "") + "\n"
            return text.strip()
        except ImportError:
            raise ImportError("Install pypdf or pdfplumber: pip install pypdf")


def extract_project_params(pdf_text: str) -> dict:
    """Use LLM to extract structured project parameters from PDF text."""
    from utils.llm_provider import get_llm_raw

    prompt = f"""You are an expert project analyst. Extract project parameters from this project status report.

PDF CONTENT:
{pdf_text[:4000]}

Extract and return ONLY a JSON object with these exact fields:
{{
  "name": "<project name, or 'Unknown Project' if not found>",
  "sector": "<one of: Technology, Finance, Healthcare, Retail, Logistics, Government, Education, Energy>",
  "region": "<one of: Global, North America, Europe, Asia Pacific, Middle East, Latin America, Africa, South Asia>",
  "budget": <number in USD, default 1000000>,
  "timeline_months": <integer months, default 12>,
  "completion_pct": <integer 0-100, from percent complete field>,
  "schedule_delay_weeks": <integer weeks behind schedule, 0 if on schedule>,
  "payment_status": "<one of: ON_TRACK, DELAYED, AT_RISK, DEFAULT>",
  "resource_status": "<one of: STABLE, AT_RISK, CRITICAL>",
  "critical_resources": <integer count of critical team members, default 3>,
  "resignations": <integer resignations this month, default 0>,
  "client_satisfaction": "<one of: HIGH, MEDIUM, LOW, CRITICAL>",
  "tech_debt": "<one of: LOW, MEDIUM, HIGH, CRITICAL>",
  "notes": "<brief summary of key issues from open risks and issues sections, max 200 chars>"
}}

EXTRACTION RULES:
- completion_pct: Look for "Percent Complete", "% Complete", "xx%" in the document
- schedule_delay_weeks: If schedule is RED or behind, estimate weeks. If GREEN/on schedule = 0
- payment_status: If cost is RED = AT_RISK, YELLOW = DELAYED, GREEN = ON_TRACK
- resource_status: If resource issues mentioned = AT_RISK or CRITICAL, else STABLE
- client_satisfaction: If client complaints or issues mentioned = MEDIUM or LOW, else HIGH
- tech_debt: If technical issues mentioned = MEDIUM or HIGH, else LOW
- notes: Extract from "Open Issues" and "Open Risks" sections

Return ONLY the JSON object, no extra text.
"""

    try:
        text = get_llm_raw(prompt)

        # Clean and parse JSON
        text = text.strip()
        if "```" in text:
            lines = text.split("\n")
            text = "\n".join(l for l in lines if not l.strip().startswith("```"))
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(text[start:end])
            # Validate and clamp values
            data["completion_pct"]       = max(0, min(100, int(data.get("completion_pct", 0))))
            data["schedule_delay_weeks"] = max(0, int(data.get("schedule_delay_weeks", 0)))
            data["budget"]               = max(10000, float(data.get("budget", 1000000)))
            data["timeline_months"]      = max(1, min(120, int(data.get("timeline_months", 12))))
            data["critical_resources"]   = max(0, int(data.get("critical_resources", 3)))
            data["resignations"]         = max(0, int(data.get("resignations", 0)))
            # Validate enums
            if data.get("payment_status")     not in ["ON_TRACK","DELAYED","AT_RISK","DEFAULT"]:   data["payment_status"]     = "ON_TRACK"
            if data.get("resource_status")    not in ["STABLE","AT_RISK","CRITICAL"]:               data["resource_status"]    = "STABLE"
            if data.get("client_satisfaction") not in ["HIGH","MEDIUM","LOW","CRITICAL"]:           data["client_satisfaction"] = "HIGH"
            if data.get("tech_debt")          not in ["LOW","MEDIUM","HIGH","CRITICAL"]:             data["tech_debt"]          = "LOW"
            if data.get("sector") not in ["Technology","Finance","Healthcare","Retail","Logistics","Government","Education","Energy"]:
                data["sector"] = "Technology"
            if data.get("region") not in ["Global","North America","Europe","Asia Pacific","Middle East","Latin America","Africa","South Asia"]:
                data["region"] = "Global"
            return data
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")

    return {}
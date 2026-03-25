"""
config.py — Central configuration for AI Project Risk Manager
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

# ── LLM ──────────────────────────────────────────────────────
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "groq")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL      = os.getenv("GROQ_MODEL", "llama3-70b-8192")

# ── AWS S3 ───────────────────────────────────────────────────
AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION            = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET             = os.getenv("S3_BUCKET", "risk-manager-vectorstore")

# ── ChromaDB ─────────────────────────────────────────────────
CHROMA_PERSIST_DIR     = os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "vectorstore" / "chroma_db"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "risk_knowledge_base")

# ── World Bank ───────────────────────────────────────────────
WORLD_BANK_BASE_URL = os.getenv("WORLD_BANK_BASE_URL", "https://api.worldbank.org/v2")
WORLD_BANK_COUNTRY  = os.getenv("WORLD_BANK_COUNTRY", "WLD")

WORLD_BANK_INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "GDP Growth Rate (%)",
    "FP.CPI.TOTL.ZG":    "Inflation Rate (%)",
    "SL.UEM.TOTL.ZS":    "Unemployment Rate (%)",
    "IT.NET.USER.ZS":    "Tech Adoption (%)",
}

# ── Paths ────────────────────────────────────────────────────
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)

# ── Risk Levels ──────────────────────────────────────────────
RISK_COLORS = {
    "CRITICAL": "#ff2d55",
    "HIGH":     "#ff6b35",
    "MEDIUM":   "#ffd166",
    "LOW":      "#06d6a0",
}

def score_to_level(score: float) -> str:
    if score >= 75: return "CRITICAL"
    if score >= 50: return "HIGH"
    if score >= 25: return "MEDIUM"
    return "LOW"

AGENT_META = {
    "market":    {"name": "Market Analysis Agent",  "icon": "📈", "color": "#00d4aa"},
    "project":   {"name": "Project Status Agent",   "icon": "🗂️",  "color": "#7c6cf8"},
    "risk":      {"name": "Risk Scoring Agent",     "icon": "⚠️",  "color": "#ff6b35"},
    "reporting": {"name": "Reporting Agent",        "icon": "📊",  "color": "#ffd166"},
    "manager":   {"name": "Project Risk Manager",   "icon": "🧠",  "color": "#06d6a0"},
}
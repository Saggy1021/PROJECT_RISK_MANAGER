import logging
import uuid
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, model_validator
from pydantic import ConfigDict
from supabase import create_client, Client
import os

logger = logging.getLogger(__name__)

SUPABASE_URL = os.getenv('SUPABASE_URL', '')
SUPABASE_KEY = os.getenv('SUPABASE_KEY', '')
TABLE = 'projects'

def _get_client() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_KEY)

class ProjectModel(BaseModel):
    model_config = ConfigDict(
        str_to_lower=True,
        from_attributes=True,
    )
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str
    sector: str = 'Technology'
    region: str = 'Global'
    budget: float = 1000000
    timeline_months: int = 12
    completion_pct: int = Field(ge=0, le=100, default=0)
    schedule_delay_weeks: int = Field(ge=0, default=0)
    payment_status: str = 'ON_TRACK'
    resource_status: str = 'STABLE'
    critical_resources: int = Field(ge=0, default=3)
    resignations: int = Field(ge=0, default=0)
    client_satisfaction: str = 'HIGH'
    tech_debt: str = 'LOW'
    notes: str = ''
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    last_analyzed: Optional[str] = None
    last_risk_level: Optional[str] = None
    last_risk_score: Optional[int] = None
    last_analysis: Optional[dict] = None
    risk_history: list = Field(default_factory=list)

    @model_validator(mode='before')
    @classmethod
    def val_payment(cls, v):
        if isinstance(v, dict):
            payment = v.get('payment_status', '').upper()
            if payment not in {"ON_TRACK", "DELAYED", "AT_RISK", "DEFAULT"}:
                raise ValueError("payment_status must be one of {\"ON_TRACK\", \"DELAYED\", \"AT_RISK\", \"DEFAULT\"}")
            v['payment_status'] = payment
        return v

    @model_validator(mode='before')
    @classmethod
    def val_resource(cls, v):
        if isinstance(v, dict):
            resource = v.get('resource_status', '').upper()
            if resource not in {"STABLE", "AT_RISK", "CRITICAL"}:
                raise ValueError("resource_status must be one of {\"STABLE\", \"AT_RISK\", \"CRITICAL\"}")
            v['resource_status'] = resource
        return v

    def risk_hint(self) -> int:
        s = 10
        s += min(30, self.schedule_delay_weeks * 5)
        s += {"ON_TRACK": 0, "DELAYED": 20, "AT_RISK": 35, "DEFAULT": 50}.get(self.payment_status, 10)
        s += {"STABLE": 0, "AT_RISK": 20, "CRITICAL": 40}.get(self.resource_status, 10)
        s += min(20, self.resignations * 10)
        s += {"HIGH": 0, "MEDIUM": 10, "LOW": 20, "CRITICAL": 30}.get(self.client_satisfaction, 10)
        s += {"LOW": 0, "MEDIUM": 8, "HIGH": 15, "CRITICAL": 25}.get(self.tech_debt, 5)
        return min(100, s)

    def to_text(self) -> str:
        return f"""PROJECT: {self.name}
Sector: {self.sector} | Region: {self.region}
Budget: ${self.budget:,.0f} | Timeline: {self.timeline_months} months
Completion: {self.completion_pct}% | Schedule Delay: {self.schedule_delay_weeks} weeks
Payment Status: {self.payment_status}
Resource Status: {self.resource_status} | Critical Resources: {self.critical_resources}
Resignations This Month: {self.resignations}
Client Satisfaction: {self.client_satisfaction}
Technical Debt: {self.tech_debt}
Notes: {self.notes or 'None'}"""

def _row_to_model(row: dict) -> ProjectModel:
    """Convert Supabase row to ProjectModel."""
    return ProjectModel.model_validate({
        "id": row["id"],
        "name": row["name"],
        "sector": row.get("sector", "Technology"),
        "region": row.get("region", "Global"),
        "budget": float(row.get("budget", 1000000)),
        "timeline_months": int(row.get("timeline_months", 12)),
        "completion_pct": int(row.get("completion_pct", 0)),
        "schedule_delay_weeks": int(row.get("schedule_delay_weeks", 0)),
        "payment_status": row.get("payment_status", "ON_TRACK"),
        "resource_status": row.get("resource_status", "STABLE"),
        "critical_resources": int(row.get("critical_resources", 3)),
        "resignations": int(row.get("resignations", 0)),
        "client_satisfaction": row.get("client_satisfaction", "HIGH"),
        "tech_debt": row.get("tech_debt", "LOW"),
        "notes": row.get("notes", ""),
        "created_at": row.get("created_at") or datetime.utcnow().isoformat(),
        "last_analyzed": row.get("last_analyzed"),
        "last_risk_level": row.get("last_risk_level"),
        "last_risk_score": row.get("last_risk_score"),
        "last_analysis": row.get("last_analysis"),
        "risk_history": row.get("risk_history") or [],
    })

def _model_to_row(p: ProjectModel) -> dict:
    """Convert ProjectModel to Supabase row dict."""
    return p.model_dump(exclude_none=True)

class ProjectStore:
    def add(self, p: ProjectModel) -> ProjectModel:
        try:
            _get_client().table(TABLE).insert(_model_to_row(p)).execute()
        except Exception as e:
            logger.error(f'Supabase add error: {e}')
        return p

    def update(self, p: ProjectModel) -> ProjectModel:
        try:
            _get_client().table(TABLE).upsert(_model_to_row(p)).execute()
        except Exception as e:
            logger.error(f'Supabase update error: {e}')
        return p

    def delete(self, pid: str) -> bool:
        try:
            _get_client().table(TABLE).delete().eq("id", pid).execute()
            return True
        except Exception as e:
            logger.error(f'Supabase delete error: {e}')
            return False

    def get(self, pid: str) -> Optional[ProjectModel]:
        try:
            res = _get_client().table(TABLE).select("*").eq("id", pid).execute()
            if res.data:
                return _row_to_model(res.data[0])
        except Exception as e:
            logger.error(f'Supabase get error: {e}')
        return None

    def list_all(self) -> list[ProjectModel]:
        try:
            res = _get_client().table(TABLE).select("*").order("created_at", desc=True).execute()
            return [_row_to_model(r) for r in res.data]
        except Exception as e:
            logger.error(f'Supabase list error: {e}')
            return []

    def update_risk(self, pid: str, level: str, score: int, analysis: dict = None):
        p = self.get(pid)
        if p:
            now = datetime.utcnow().isoformat()
            p.last_analyzed = now
            p.last_risk_level = level
            p.last_risk_score = score
            if analysis:
                p.last_analysis = analysis
            p.risk_history.append({
                "score": score,
                "level": level,
                "timestamp": now,
            })
            p.risk_history = p.risk_history[-50:]
            self.update(p)

project_store = ProjectStore()


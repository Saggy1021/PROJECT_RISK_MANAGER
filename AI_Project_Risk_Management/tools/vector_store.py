"""
tools/vector_store.py
ChromaDB vector store with S3 sync for persistence.

Flow:
  App startup  → download chroma_db/ from S3 ONLY if local copy missing
  After report → upload updated chroma_db/ to S3
  Streamlit Cloud restart → downloads fresh from S3 automatically
"""
import logging
import os
import shutil
import tarfile
import tempfile
import atexit
from datetime import datetime

import chromadb
from chromadb.config import Settings

from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME

logger = logging.getLogger(__name__)

# ── AWS Config ────────────────────────────────────────────────
AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION            = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET             = os.getenv("S3_BUCKET", "risk-manager-vectorstore")
S3_KEY                = "chroma_db.tar.gz"

# ── Built-in risk knowledge ───────────────────────────────────
KNOWLEDGE_BASE = [
    {"id":"kb001","text":"Resource resignation during critical project phase creates single point of failure. Immediate knowledge transfer and backup resource identification are essential. Cross-train at least two team members on each critical component.","category":"resource_risk"},
    {"id":"kb002","text":"Payment delays beyond 30 days indicate client cash flow stress or dissatisfaction. Escalate to executive sponsor, schedule health review, and consider milestone-based payment restructuring.","category":"financial_risk"},
    {"id":"kb003","text":"Schedule delays compound exponentially in IT projects. A 2-week delay at 40% completion typically results in 6-8 week final overrun due to dependency cascades. Immediate re-baselining and scope negotiation are recommended.","category":"schedule_risk"},
    {"id":"kb004","text":"High technical debt significantly increases delivery risk. Refactoring cycles create unplanned sprints and burnout. Dedicate 20% capacity per sprint for debt reduction.","category":"technical_risk"},
    {"id":"kb005","text":"Inflation above 5% in IT markets translates to 8-15% salary pressure annually. Maintain 10-12% budget contingency for multi-year IT projects in high-inflation economies.","category":"market_risk"},
    {"id":"kb006","text":"Client satisfaction dropping to MEDIUM or LOW is a leading indicator of contract termination. Bi-weekly executive touchpoints and transparent dashboards are critical interventions.","category":"delivery_risk"},
    {"id":"kb007","text":"Projects with more than 3 simultaneous critical risks have 78% probability of missing delivery date. Immediate risk triage and executive escalation are non-negotiable.","category":"composite_risk"},
    {"id":"kb008","text":"ERP and cloud migration projects have 60% average cost overrun rate driven by scope creep, data migration complexity, and integration failures. Include 25% contingency buffer.","category":"financial_risk"},
    {"id":"kb009","text":"Low unemployment below 4% increases voluntary attrition by 30-40%. Retention packages, flexible work, and clear career paths should be implemented proactively.","category":"resource_risk"},
    {"id":"kb010","text":"Offshore resource models introduce currency, timezone, and communication risks. Factor 10-15% coordination overhead into offshore-heavy project schedules.","category":"resource_risk"},
]


def _get_s3_client():
    import boto3
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    )


def _s3_available() -> bool:
    return bool(AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY and S3_BUCKET)


def _local_chroma_exists() -> bool:
    """Check if a valid local ChromaDB exists (has sqlite file)."""
    sqlite_path = os.path.join(CHROMA_PERSIST_DIR, "chroma.sqlite3")
    return os.path.exists(sqlite_path)


def _download_from_s3() -> bool:
    """
    Download and extract chroma_db.tar.gz from S3.
    ONLY runs if local ChromaDB does NOT exist — avoids Windows file-lock issues.
    """
    if not _s3_available():
        logger.info("S3 not configured — using local ChromaDB only")
        return False

    # ── KEY FIX: skip download if local copy already exists ──
    if _local_chroma_exists():
        logger.info("Local ChromaDB exists — skipping S3 download to avoid file-lock conflict")
        return False

    try:
        s3 = _get_s3_client()

        # Download tar to temp file
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tar_path = tmp.name
        s3.download_file(S3_BUCKET, S3_KEY, tar_path)

        # Extract into parent directory
        parent = os.path.dirname(CHROMA_PERSIST_DIR)
        os.makedirs(parent, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=parent)

        os.unlink(tar_path)
        logger.info("ChromaDB downloaded and restored from S3")
        return True

    except Exception as e:
        if "404" in str(e) or "NoSuchKey" in str(e):
            logger.info("No existing ChromaDB in S3 — starting fresh")
        else:
            logger.warning(f"S3 download error: {e}")
        if "tar_path" in locals() and os.path.exists(tar_path):
            try:
                os.unlink(tar_path)
            except Exception:
                pass
        return False


def _upload_to_s3() -> bool:
    """Compress and upload chroma_db/ to S3."""
    if not _s3_available():
        return False
    if not os.path.exists(CHROMA_PERSIST_DIR):
        return False
    try:
        s3 = _get_s3_client()
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tmp_path = tmp.name
        folder_name = os.path.basename(CHROMA_PERSIST_DIR)
        with tarfile.open(tmp_path, "w:gz") as tar:
            tar.add(CHROMA_PERSIST_DIR, arcname=folder_name)
        s3.upload_file(tmp_path, S3_BUCKET, S3_KEY)
        os.unlink(tmp_path)
        logger.info("ChromaDB backed up to S3")
        return True
    except Exception as e:
        logger.warning(f"S3 upload failed: {e}")
        return False


def upload_pdf_to_s3(pdf_bytes: bytes, filename: str):
    """
    Upload a PDF report directly to S3 under reports/ prefix.
    Returns the S3 key on success, None on failure.
    """
    if not _s3_available():
        logger.info("S3 not configured — PDF not uploaded")
        return None
    try:
        s3  = _get_s3_client()
        key = f"reports/{filename}"
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=pdf_bytes,
            ContentType="application/pdf",
        )
        logger.info(f"PDF report uploaded to S3: s3://{S3_BUCKET}/{key}")
        return key
    except Exception as e:
        logger.warning(f"PDF S3 upload failed: {e}")
        return None


class RiskVectorStore:
    def __init__(self):
        self._client     = None
        self._collection = None
        self._ready      = False

        def _shutdown():
            if self._client:
                try:
                    self._client.close()
                    logger.info("ChromaDB client closed on exit")
                except Exception:
                    pass
        atexit.register(_shutdown)

    def initialize(self) -> bool:
        try:
            # Download from S3 only if local copy is missing
            _download_from_s3()

            os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

            # Use same settings every time to avoid "different settings" error
            self._client = chromadb.PersistentClient(
                path=CHROMA_PERSIST_DIR,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            self._collection = self._client.get_or_create_collection(
                name=CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            self._seed()
            self._ready = True
            logger.info(f"ChromaDB ready — {self._collection.count()} docs")
            return True
        except Exception as e:
            logger.error(f"ChromaDB init failed: {e}")
            return False

    def _seed(self):
        try:
            existing = set(self._collection.get(
                ids=[k["id"] for k in KNOWLEDGE_BASE]
            ).get("ids", []))
        except Exception:
            existing = set()

        new_docs = [k for k in KNOWLEDGE_BASE if k["id"] not in existing]
        if new_docs:
            self._collection.add(
                ids=[k["id"] for k in new_docs],
                documents=[k["text"] for k in new_docs],
                metadatas=[{"category": k["category"]} for k in new_docs],
            )
            logger.info(f"Seeded {len(new_docs)} knowledge entries into ChromaDB and S3")
            _upload_to_s3()   # always sync seeds to S3
        else:
            logger.info("Knowledge base already seeded — ensuring S3 is current")
            _upload_to_s3()   # still sync so S3 never misses seed entries

    def query(self, text: str, n: int = 3) -> list:
        if not self._ready:
            self.initialize()
        try:
            r = self._collection.query(
                query_texts=[text],
                n_results=min(n, self._collection.count()),
            )
            docs  = r.get("documents", [[]])[0]
            metas = r.get("metadatas", [[]])[0]
            dists = r.get("distances", [[]])[0]
            return [
                {"text": d, "category": m.get("category", ""), "relevance": round(1 - dist, 3)}
                for d, m, dist in zip(docs, metas, dists)
            ]
        except Exception as e:
            logger.error(f"ChromaDB query error: {e}")
            return []

    def store_report(
        self,
        project_id: str,
        project_name: str,
        risk_level: str,
        risk_score: int,
        summary: str,
        full_analysis: dict = None,
    ):
        """Store analysis report in ChromaDB and sync to S3."""
        if not self._ready:
            self.initialize()
        now       = datetime.utcnow()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        doc_id    = f"rpt_{project_id}_{timestamp}"
        try:
            self._collection.add(
                ids=[doc_id],
                documents=[summary],
                metadatas=[{
                    "category": "project_report",
                    "project":  project_name,
                    "level":    risk_level,
                    "score":    str(risk_score),
                    "date":     now.date().isoformat(),
                }],
            )
            logger.info(f"Stored report {doc_id} in ChromaDB")
            _upload_to_s3()
        except Exception as e:
            logger.error(f"Failed to store report: {e}")

    def get_rag_context(self, project: dict) -> str:
        queries = []
        if project.get("resignations", 0) > 0:
            queries.append("resource resignation knowledge transfer risk")
        if project.get("payment_status") in ("DELAYED", "DEFAULT"):
            queries.append("payment delay financial risk mitigation")
        if project.get("schedule_delay_weeks", 0) > 0:
            queries.append("schedule delay overrun recovery plan")
        if project.get("tech_debt") in ("HIGH", "CRITICAL"):
            queries.append("technical debt delivery risk management")
        queries.append(f"{project.get('sector', 'IT')} project risk")

        seen, parts = set(), []
        for q in queries[:3]:
            for doc in self.query(q, n=3):
                if doc["text"] not in seen:
                    seen.add(doc["text"])
                    parts.append(f"[{doc['category'].upper()}] {doc['text']}")
        return "\n\n".join(parts[:5]) if parts else "No specific context available."

    def clear_old_reports(self) -> int:
        """Delete all rpt_* documents from ChromaDB and sync to S3."""
        if not self._ready:
            self.initialize()
        try:
            all_ids = self._collection.get()["ids"]
            rpt_ids = [i for i in all_ids if i.startswith("rpt_")]
            if rpt_ids:
                self._collection.delete(ids=rpt_ids)
                _upload_to_s3()
                logger.info(f"Cleared {len(rpt_ids)} old reports")
            return len(rpt_ids)
        except Exception as e:
            logger.error(f"Failed to clear reports: {e}")
            return 0

    def delete_project_reports(self, project_id: str) -> int:
        """Delete all ChromaDB report entries for a specific project and sync to S3."""
        if not self._ready:
            self.initialize()
        try:
            all_ids = self._collection.get()["ids"]
            rpt_ids = [i for i in all_ids if i.startswith(f"rpt_{project_id}_")]
            if rpt_ids:
                self._collection.delete(ids=rpt_ids)
                _upload_to_s3()
                logger.info(f"Deleted {len(rpt_ids)} ChromaDB reports for project {project_id}")
            return len(rpt_ids)
        except Exception as e:
            logger.error(f"Failed to delete project reports: {e}")
            return 0

    def delete_project_pdfs_from_s3(self, project_name: str) -> int:
        """Delete all PDF reports for a project from S3 reports/ prefix."""
        if not _s3_available():
            return 0
        deleted = 0
        try:
            s3     = _get_s3_client()
            prefix = f"reports/risk_report_{project_name.replace(' ', '_')}_"
            resp   = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
            keys   = [obj["Key"] for obj in resp.get("Contents", [])]
            for key in keys:
                s3.delete_object(Bucket=S3_BUCKET, Key=key)
                deleted += 1
                logger.info(f"Deleted S3 PDF: {key}")
        except Exception as e:
            logger.warning(f"S3 PDF delete failed: {e}")
        return deleted


# Singleton
vector_store = RiskVectorStore()
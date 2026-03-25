"""
check_s3_chroma.py
Run from project root:  python check_s3_chroma.py

Checks:
  1. S3 bucket reachability
  2. chroma_db.tar.gz exists in S3 + its size and last modified
  3. Downloads the tar, extracts to temp dir, opens ChromaDB
  4. Lists all document IDs and counts kb* vs rpt* entries
  5. Prints the full text of all 10 seed entries
"""
import os, sys, tarfile, tempfile, shutil
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION            = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET             = os.getenv("S3_BUCKET", "risk-manager-vectorstore")
S3_KEY                = "chroma_db.tar.gz"
COLLECTION_NAME       = os.getenv("CHROMA_COLLECTION_NAME", "risk_knowledge_base")

SEP  = "─" * 60
SEP2 = "═" * 60

def check_s3():
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError

    print(SEP2)
    print("  S3 CHECK")
    print(SEP2)

    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        print("❌  AWS credentials not set in .env")
        return None

    try:
        s3 = boto3.client(
            "s3",
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        )

        # Check bucket accessible
        s3.head_bucket(Bucket=S3_BUCKET)
        print(f"✅  Bucket reachable     : s3://{S3_BUCKET}")

        # Check tar exists
        try:
            meta = s3.head_object(Bucket=S3_BUCKET, Key=S3_KEY)
            size_kb = meta["ContentLength"] / 1024
            modified = meta["LastModified"].strftime("%Y-%m-%d %H:%M:%S UTC")
            print(f"✅  chroma_db.tar.gz    : EXISTS")
            print(f"    Size               : {size_kb:.1f} KB")
            print(f"    Last Modified      : {modified}")
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                print(f"❌  chroma_db.tar.gz    : NOT FOUND in S3")
                return None
            raise

        # List all objects in bucket
        print()
        print("  All objects in bucket:")
        resp = s3.list_objects_v2(Bucket=S3_BUCKET)
        for obj in resp.get("Contents", []):
            print(f"    {obj['Key']:<45} {obj['Size']/1024:>8.1f} KB  {obj['LastModified'].strftime('%Y-%m-%d %H:%M')}")

        return s3

    except NoCredentialsError:
        print("❌  Invalid AWS credentials")
        return None
    except Exception as e:
        print(f"❌  S3 error: {e}")
        return None


def check_chroma(s3):
    import chromadb
    from chromadb.config import Settings

    print()
    print(SEP2)
    print("  CHROMADB CONTENT CHECK  (downloaded from S3)")
    print(SEP2)

    tmp_dir = tempfile.mkdtemp(prefix="chroma_check_")
    tar_path = os.path.join(tmp_dir, "chroma_db.tar.gz")

    try:
        # Download tar
        print(f"⬇️   Downloading tar from S3...")
        s3.download_file(S3_BUCKET, S3_KEY, tar_path)
        print(f"✅  Downloaded to temp dir")

        # Extract
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=tmp_dir)
        print(f"✅  Extracted successfully")

        # Find the chroma_db folder
        chroma_dir = None
        for item in Path(tmp_dir).iterdir():
            if item.is_dir() and "chroma" in item.name.lower():
                chroma_dir = str(item)
                break
        if not chroma_dir:
            chroma_dir = os.path.join(tmp_dir, "chroma_db")

        print(f"    ChromaDB path       : {chroma_dir}")

        # Open ChromaDB read-only
        client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )

        try:
            col = client.get_collection(COLLECTION_NAME)
        except Exception:
            print(f"❌  Collection '{COLLECTION_NAME}' not found")
            print(f"    Available collections: {[c.name for c in client.list_collections()]}")
            return

        all_docs = col.get()
        ids   = all_docs["ids"]
        texts = all_docs["documents"]
        metas = all_docs["metadatas"]

        kb_ids  = sorted([i for i in ids if i.startswith("kb")])
        rpt_ids = sorted([i for i in ids if i.startswith("rpt_")])
        other   = sorted([i for i in ids if not i.startswith("kb") and not i.startswith("rpt_")])

        print()
        print(f"  Total documents        : {len(ids)}")
        print(f"  Seed entries (kb*)     : {len(kb_ids)}  {'✅ all 10 present' if len(kb_ids) == 10 else '⚠️  EXPECTED 10'}")
        print(f"  Report entries (rpt_*) : {len(rpt_ids)}")
        if other:
            print(f"  Other entries          : {len(other)} → {other}")

        # Seed entries detail
        print()
        print(SEP)
        print("  SEED ENTRIES (kb001–kb010)")
        print(SEP)
        id_to_text = dict(zip(ids, texts))
        id_to_meta = dict(zip(ids, metas))

        expected = [f"kb{str(i).zfill(3)}" for i in range(1, 11)]
        for kid in expected:
            if kid in id_to_text:
                cat  = id_to_meta[kid].get("category", "?")
                text = id_to_text[kid][:100] + ("..." if len(id_to_text[kid]) > 100 else "")
                print(f"  ✅ {kid}  [{cat}]")
                print(f"     {text}")
            else:
                print(f"  ❌ {kid}  MISSING")

        # Report entries detail
        if rpt_ids:
            print()
            print(SEP)
            print(f"  REPORT ENTRIES ({len(rpt_ids)} found)")
            print(SEP)
            for rid in rpt_ids:
                meta = id_to_meta.get(rid, {})
                print(f"  📄 {rid}")
                print(f"     project={meta.get('project','?')}  level={meta.get('level','?')}  score={meta.get('score','?')}  date={meta.get('date','?')}")
        else:
            print()
            print("  ℹ️   No report entries (rpt_*) found — ChromaDB only has seed data")

    finally:
        try:
            client.close()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print()
        print("  Temp dir cleaned up ✅")


if __name__ == "__main__":
    s3 = check_s3()
    if s3:
        check_chroma(s3)
    print()
    print(SEP2)
    print("  CHECK COMPLETE")
    print(SEP2)
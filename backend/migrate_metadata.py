
import json
from datetime import datetime
from pathlib import Path

from backend.database import SessionLocal, create_tables
from backend.db_models import Document


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"


def migrate_documents():
    create_tables()

    migrated = 0
    skipped = 0

    with SessionLocal.begin() as db:
        for metadata_file in DOCUMENTS_DIR.glob("*/metadata.json"):
            with metadata_file.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            document_id = metadata["document_id"]

            # Avoid inserting an existing document twice
            if db.get(Document, document_id):
                skipped += 1
                continue

            document_dir = metadata_file.parent

            # Verify the existing FAISS index is complete
            if not all(
                (document_dir / filename).is_file()
                for filename in ("index.faiss", "chunks.pkl")
            ):
                print(f"Incomplete index: {metadata['filename']}")
                skipped += 1
                continue

            document = Document(
                id=document_id,
                filename=metadata["filename"],
                sha256=metadata["sha256"],
                index_path=str(document_dir.resolve()),
                chunk_count=metadata["chunk_count"],
                vector_dimension=metadata["vector_dimension"],
                status="READY",
                created_at=datetime.fromisoformat(metadata["created_at"]),
            )

            db.add(document)
            migrated += 1

    print("Migration completed")
    print("Migrated:", migrated)
    print("Skipped:", skipped)


if __name__ == "__main__":
    migrate_documents()

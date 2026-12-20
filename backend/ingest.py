
import hashlib
import json
import uuid
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.db_models import (
    Document,
    DocumentChunk,
    ChunkEmbedding,
    EmbeddingProfile,
)
from backend.embeddings import load_chunks, create_embeddings


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_PROVIDER = "Cohere"
EMBEDDING_MODEL = "embed-english-v3.0"
EMBEDDING_DIMENSION = 1024


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_file_hash(pdf_path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a PDF."""

    sha256 = hashlib.sha256()

    with open(pdf_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def serialize_metadata(metadata: dict) -> dict:
    """
    Convert chunk metadata into JSON-compatible data.

    Some document-processing libraries may include values
    that JSON cannot serialize directly. default=str safely
    converts those values into strings.
    """

    return json.loads(
        json.dumps(metadata or {}, default=str)
    )


def get_embedding_profile(db: Session) -> EmbeddingProfile:
    """
    Find the existing Cohere embedding profile.

    Create it if this is the first ingestion.
    """

    profile = db.scalar(
        select(EmbeddingProfile).where(
            EmbeddingProfile.provider == EMBEDDING_PROVIDER,
            EmbeddingProfile.model_name == EMBEDDING_MODEL,
            EmbeddingProfile.dimension == EMBEDDING_DIMENSION,
        )
    )

    if profile is None:
        profile = EmbeddingProfile(
            id=str(uuid.uuid4()),
            provider=EMBEDDING_PROVIDER,
            model_name=EMBEDDING_MODEL,
            dimension=EMBEDDING_DIMENSION,
            is_active=True,
        )

        db.add(profile)
        db.flush()

    return profile


# ============================================================
# MAIN POSTGRESQL INGESTION PIPELINE
# ============================================================

def build_index(
    pdf_path: str | Path,
    original_filename: str | None = None,
    document_id: str | None = None,
    db: Session | None = None,
):
    """
    Extract a PDF, create chunks and embeddings,
    and store everything in PostgreSQL + pgvector.

    IMPORTANT:
    The Document database row must already exist.

    The caller is responsible for committing the transaction.
    """

    # --------------------------------------------------------
    # STEP 1: Validate inputs
    # --------------------------------------------------------

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "The input file must have a .pdf extension."
        )

    if pdf_path.stat().st_size == 0:
        raise ValueError("The PDF file is empty.")

    if db is None:
        raise ValueError(
            "A SQLAlchemy database session is required."
        )

    if not document_id:
        raise ValueError("Document ID is required.")

    # --------------------------------------------------------
    # STEP 2: Find the existing document
    # --------------------------------------------------------

    document = db.scalar(
        select(Document).where(
            Document.id == document_id
        )
    )

    if document is None:
        raise ValueError(
            f"Document not found in PostgreSQL: {document_id}. "
            "Create the Document row before ingestion."
        )

    filename = original_filename or pdf_path.name
    file_hash = calculate_file_hash(pdf_path)

    print("\n" + "=" * 60)
    print("DOCMIND POSTGRESQL INGESTION")
    print("=" * 60)

    print("Document ID:", document_id)
    print("Filename:", filename)

    # --------------------------------------------------------
    # STEP 3: Extract and create chunks
    # --------------------------------------------------------

    print("\nExtracting PDF content and creating chunks...")

    chunks = load_chunks(str(pdf_path))

    if not chunks:
        raise ValueError(
            "No text chunks were extracted from the PDF."
        )

    print("Number of chunks:", len(chunks))

    # --------------------------------------------------------
    # STEP 4: Generate Cohere embeddings
    # --------------------------------------------------------

    print("\nGenerating Cohere embeddings...")

    vectors = create_embeddings(chunks)

    if len(vectors) != len(chunks):
        raise ValueError(
            "The number of embeddings does not match "
            "the number of chunks."
        )

    for index, vector in enumerate(vectors):
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Chunk {index} has an invalid embedding dimension. "
                f"Expected {EMBEDDING_DIMENSION}, "
                f"received {len(vector)}."
            )

    print("Generated vectors:", len(vectors))
    print("Vector dimension:", EMBEDDING_DIMENSION)

    # --------------------------------------------------------
    # STEP 5: Get or create the embedding profile
    # --------------------------------------------------------

    profile = get_embedding_profile(db)

    print("Embedding profile ID:", profile.id)

    # --------------------------------------------------------
    # STEP 6: Remove old chunks for this document
    # --------------------------------------------------------
    # If the document is being reprocessed, remove its old
    # chunks. PostgreSQL's ON DELETE CASCADE removes their
    # associated embeddings automatically.
    #
    # This change is part of the current transaction.
    # If ingestion fails and the caller rolls back, the old
    # chunks are restored.

    db.execute(
        delete(DocumentChunk).where(
            DocumentChunk.document_id == document_id
        )
    )

    db.flush()

    # --------------------------------------------------------
    # STEP 7: Save document chunks
    # --------------------------------------------------------

    print("\nSaving chunks in PostgreSQL...")

    database_chunks = []

    for index, chunk in enumerate(chunks):

        chunk_metadata = serialize_metadata(
            chunk.metadata
        )

        logical_chunk_id = str(
            chunk_metadata.get(
                "chunk_id",
                f"chunk-{index:04d}",
            )
        )

        database_chunk = DocumentChunk(
            id=str(uuid.uuid4()),
            document_id=document_id,
            chunk_id=logical_chunk_id,
            chunk_index=index,
            content=chunk.page_content,
            chunk_metadata=chunk_metadata,
        )

        database_chunks.append(database_chunk)

    db.add_all(database_chunks)

    # Flush generates the database rows before embeddings
    # reference their primary keys.
    db.flush()

    print(
        "Chunks saved:",
        len(database_chunks),
    )

    # --------------------------------------------------------
    # STEP 8: Save embeddings in pgvector
    # --------------------------------------------------------

    print("\nSaving embeddings in pgvector...")

    database_embeddings = []

    for database_chunk, vector in zip(
        database_chunks,
        vectors,
    ):

        database_embedding = ChunkEmbedding(
            id=str(uuid.uuid4()),
            document_chunk_id=database_chunk.id,
            profile_id=profile.id,
            embedding=[float(value) for value in vector],
        )

        database_embeddings.append(database_embedding)

    db.add_all(database_embeddings)
    db.flush()

    print(
        "Embeddings saved:",
        len(database_embeddings),
    )

    # --------------------------------------------------------
    # STEP 9: Update document metadata
    # --------------------------------------------------------

    document.filename = filename
    document.sha256 = file_hash
    document.chunk_count = len(chunks)
    document.vector_dimension = EMBEDDING_DIMENSION
    document.status = "READY"

    db.flush()

    # --------------------------------------------------------
    # STEP 10: Return ingestion information
    # --------------------------------------------------------
    # No commit here.
    # The main.py upload endpoint controls the transaction.

    metadata = {
        "document_id": document_id,
        "filename": filename,
        "sha256": file_hash,
        "chunk_count": len(chunks),
        "vector_dimension": EMBEDDING_DIMENSION,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_profile_id": profile.id,
    }

    print("\n" + "=" * 60)
    print("POSTGRESQL INGESTION COMPLETE")
    print("=" * 60)

    return metadata

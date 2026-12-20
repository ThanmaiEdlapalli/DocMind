
# ============================================================
# IMPORTS
# ============================================================

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,        # Stores True / False values
    Computed,       # Creates a database-generated column
    DateTime,       # Stores date and time
    ForeignKey,     # Connects one table to another
    Index,          # Improves database search performance
    Integer,        # Stores whole numbers
    String,         # Stores text with a maximum length
    Text,           # Stores longer text
    UniqueConstraint,  # Prevents duplicate combinations
)

# PostgreSQL-specific data types
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

# SQLAlchemy ORM tools
from sqlalchemy.orm import Mapped, mapped_column

# pgvector allows PostgreSQL to store and search embeddings
from pgvector.sqlalchemy import Vector

# Base is the parent class for all our database models
from backend.database import Base


# ============================================================
# 1. USER TABLE
# ============================================================
# Purpose:
# Stores users who register and use DocMind.
#
# Example:
# User A uploads their resume.
# User B uploads their project documentation.
#
# Each user should access only their own documents and chats.
# This is called multi-user data isolation.
# ============================================================

class User(Base):
    __tablename__ = "users"

    # Primary key: uniquely identifies each user.
    # We will store UUID values as strings.
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    # User's email address.
    # unique=True prevents two accounts from using the same email.
    # index=True helps PostgreSQL find users by email faster.
    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        nullable=False,
        index=True,
    )

    # Stores a HASHED password, never the original password.
    # Authentication code will verify the password against this hash.
    hashed_password: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    # Indicates whether the account is active.
    # True means the user can use the application.
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    # Records when the user account was created.
    # timezone.utc stores a timezone-aware UTC timestamp.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ============================================================
# 2. DOCUMENT TABLE
# ============================================================
# Purpose:
# Stores metadata about uploaded documents.
#
# IMPORTANT:
# The actual PDF file is not stored inside this table.
# We store its location (file_path) and information about it.
#
# Example:
# filename       = resume.pdf
# chunk_count    = 25
# vector_dimension = 1024
#
# One user can upload many documents.
# Each document belongs to exactly one user.
# ============================================================

class Document(Base):
    __tablename__ = "documents"

    # A user should not upload the same file repeatedly.
    # But different users can upload the same file.
    #
    # Therefore, uniqueness is based on the combination:
    # user_id + sha256
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "sha256",
            name="uq_document_user_sha256",
        ),
    )

    # Unique identifier for this document.
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    # Foreign key connecting this document to its owner.
    #
    # References users.id.
    # CASCADE means deleting a user also deletes their documents.
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Original uploaded filename.
    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    # SHA-256 hash of the original PDF.
    #
    # Used to identify duplicate files.
    # Even if the filename changes, identical file content
    # normally produces the same hash.
    sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    # Location of the original PDF on disk or file storage.
    file_path: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    # Legacy field for the previous FAISS index location.
    # We can remove it after the PostgreSQL migration is complete.
    index_path: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    # Total number of chunks created from this document.
    chunk_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Dimension of the embeddings generated for this document.
    # Our current Cohere embedding model produces 1024 dimensions.
    vector_dimension: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Tracks the document processing state.
    # Example values: UPLOADING, PROCESSING, READY, FAILED.
    status: Mapped[str] = mapped_column(
        String(20),
        default="READY",
        nullable=False,
    )

    # When this document was uploaded.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ============================================================
# 3. DOCUMENT CHUNKS TABLE
# ============================================================
# Purpose:
# Stores the text chunks extracted from uploaded documents.
#
# RAG explanation:
# 1. User uploads a PDF.
# 2. We extract its text.
# 3. We split the text into smaller chunks.
# 4. We store those chunks in this table.
# 5. We generate embeddings for semantic search.
#
# Each document can have many chunks.
#
# We also store a PostgreSQL full-text search vector.
# This supports keyword-based search.
# ============================================================

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    __table_args__ = (

        # Prevents duplicate logical chunk IDs within one document.
        UniqueConstraint(
            "document_id",
            "chunk_id",
            name="uq_document_chunk",
        ),

        # GIN index improves PostgreSQL full-text keyword searches.
        #
        # GIN = Generalized Inverted Index.
        # It helps PostgreSQL quickly find text matching search terms.
        Index(
            "ix_document_chunks_search_vector",
            "search_vector",
            postgresql_using="gin",
        ),
    )

    # Unique database ID for this chunk.
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    # Identifies which document this chunk belongs to.
    #
    # If the document is deleted, its chunks are deleted too.
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Logical chunk identifier from our ingestion pipeline.
    # This is different from the database primary key above.
    chunk_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Position of this chunk in the original document.
    # Example: 0, 1, 2, 3...
    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Actual text content of the chunk.
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Additional information about the chunk stored as JSON.
    #
    # Example:
    # {
    #     "pages": [2, 3],
    #     "chunk_type": "text",
    #     "section": "Work Experience"
    # }
    #
    # JSONB is PostgreSQL's efficient JSON storage type.
    chunk_metadata: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    # PostgreSQL automatically generates this column from content.
    #
    # to_tsvector converts text into searchable terms.
    # 'english' applies English language processing.
    #
    # This is used for keyword-based full-text search.
    # We do not manually insert a value into this column.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', content)",
            persisted=True,
        ),
    )


# ============================================================
# 4. EMBEDDING PROFILES TABLE
# ============================================================
# Purpose:
# Stores information about embedding models used by DocMind.
#
# An embedding model converts text into numerical vectors.
#
# Example:
# Provider    = Cohere
# Model       = embed-english-v3.0
# Dimension   = 1024
#
# Why do we need this table?
# We may change embedding providers or models in the future.
# This table records which model generated each embedding.
#
# NOTE:
# Our current ChunkEmbedding table uses Vector(1024).
# This implementation supports 1024-dimensional vectors only.
# ============================================================

class EmbeddingProfile(Base):
    __tablename__ = "embedding_profiles"

    # The same provider/model/dimension combination should
    # not be registered more than once.
    __table_args__ = (
        UniqueConstraint(
            "provider",
            "model_name",
            "dimension",
            name="uq_embedding_profile",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    # Example: Cohere, OpenAI, Hugging Face.
    provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Exact embedding model name.
    # Example: embed-english-v3.0
    model_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    # Number of values in each embedding vector.
    # Current model: 1024.
    dimension: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Indicates whether this profile is currently active.
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ============================================================
# 5. CHUNK EMBEDDINGS TABLE
# ============================================================
# Purpose:
# Stores numerical embeddings generated from document chunks.
#
# Example:
# Chunk text:
# "Python is used for backend development."
#
# Embedding:
# [0.12, -0.45, 0.78, ...]
#
# These vectors allow semantic similarity search.
#
# Why separate chunks and embeddings?
# A chunk contains the original text.
# An embedding contains its numerical representation.
#
# This separation also lets us associate embeddings with
# a particular embedding model profile.
# ============================================================

class ChunkEmbedding(Base):
    __tablename__ = "chunk_embeddings"

    __table_args__ = (

        # A chunk should have only one embedding per profile.
        # This prevents duplicate embeddings for the same model.
        UniqueConstraint(
            "document_chunk_id",
            "profile_id",
            name="uq_chunk_embedding_profile",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    # Foreign key to the database ID of DocumentChunk.
    #
    # Notice:
    # This references document_chunks.id,
    # NOT the logical document_chunks.chunk_id column.
    document_chunk_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Identifies which embedding model generated this vector.
    profile_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("embedding_profiles.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Stores the actual embedding vector.
    #
    # Vector(1024) means every stored vector must contain
    # exactly 1024 numerical values.
    #
    # pgvector allows PostgreSQL to perform similarity searches.
    embedding: Mapped[list[float]] = mapped_column(
        Vector(1024),
        nullable=False,
    )


# ============================================================
# 6. CONVERSATIONS TABLE
# ============================================================
# Purpose:
# Stores each chat conversation created by a user.
#
# Example:
# Conversation 1: Resume questions
# Conversation 2: Python interview preparation
#
# One user can have multiple conversations.
# Each conversation belongs to one user.
# ============================================================


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Associate each conversation with the PDF being discussed.
    # Nullable to preserve existing conversations.
    document_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        default="New Chat",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


# ============================================================
# 7. CHAT MESSAGES TABLE
# ============================================================
# Purpose:
# Stores individual messages inside a conversation.
#
# Example:
#
# Conversation:
#   User: What is RAG?
#   Assistant: RAG stands for Retrieval-Augmented Generation.
#   User: Explain vector search.
#   Assistant: Vector search finds semantically similar content.
#
# One conversation can contain many messages.
# Each message belongs to one conversation.
# ============================================================

class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    # Identifies which conversation this message belongs to.
    #
    # If a conversation is deleted, its messages are deleted too.
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Who sent the message?
    # Expected values: "user" or "assistant".
    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    # Actual message text.
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Additional message information stored as JSON.
    #
    # Example:
    # {
    #     "source_document_ids": ["..."],
    #     "retrieval_method": "hybrid",
    #     "rerank_score": 0.92
    # }
    #
    # This field is optional metadata, not the message itself.
    message_metadata: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    # When this message was created.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

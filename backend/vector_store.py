import re
from sqlalchemy import select, func, case
from backend.query_decomposer import decompose_query
from sqlalchemy.orm import Session
from dotenv import load_dotenv

from langchain_cohere import CohereRerank
from langchain_core.documents import Document as LCDocument

from backend.embeddings import embedding_model
from backend.db_models import (
    Document,
    DocumentChunk,
    ChunkEmbedding,
    EmbeddingProfile,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

EMBEDDING_PROVIDER = "Cohere"
EMBEDDING_MODEL = "embed-english-v3.0"
EMBEDDING_DIMENSION = 1024

RERANK_MODEL = "rerank-english-v3.0"

DEFAULT_CANDIDATE_MULTIPLIER = 3

RRF_K = 60

MIN_RELEVANCE_SCORE = 0.00001

DUPLICATE_SIMILARITY_THRESHOLD = 0.90


# ============================================================
# 2. GET ACTIVE EMBEDDING PROFILE
# ============================================================

def get_embedding_profile(db: Session):
    """
    Find the embedding profile used by the current model.
    """

    profile = db.scalar(
        select(EmbeddingProfile).where(
            EmbeddingProfile.provider == EMBEDDING_PROVIDER,
            EmbeddingProfile.model_name == EMBEDDING_MODEL,
            EmbeddingProfile.dimension == EMBEDDING_DIMENSION,
            EmbeddingProfile.is_active.is_(True),
        )
    )

    if profile is None:
        raise ValueError(
            "Cohere embedding profile not found. "
            "Upload and process a document first."
        )

    return profile


# ============================================================
# 3. SEMANTIC VECTOR SEARCH
# ============================================================

def semantic_search(
    query: str,
    db: Session,
    user_id: str,
    candidate_k: int,
    document_id: str | None = None,
):
    """
    Retrieve semantically similar chunks using pgvector.

    Cosine distance:
        Lower distance means greater similarity.

    Only documents owned by the current user are searched.
    """

    if candidate_k < 1:
        raise ValueError("candidate_k must be at least 1.")

    profile = get_embedding_profile(db)

    # Generate an embedding for the user's question.
    query_vector = embedding_model.embed_query(query)

    if len(query_vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            "Query embedding dimension does not match "
            "the stored embedding dimension."
        )

    # pgvector cosine distance operator.
    distance = ChunkEmbedding.embedding.cosine_distance(
        query_vector
    )

    statement = (
        select(
            DocumentChunk,
            Document,
            distance.label("distance"),
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .join(
            ChunkEmbedding,
            ChunkEmbedding.document_chunk_id == DocumentChunk.id,
        )
        .where(
            Document.user_id == user_id,
            ChunkEmbedding.profile_id == profile.id,
        )
    )

    # Optionally search within one selected document.
    if document_id is not None:
        statement = statement.where(
            Document.id == document_id
        )

    statement = (
        statement
        .order_by(distance)
        .limit(candidate_k)
    )

    rows = db.execute(statement).all()

    results = []

    for rank, row in enumerate(rows, start=1):

        chunk = row[0]
        document = row[1]
        chunk_distance = float(row[2])

        results.append({
            "rank": rank,
            "index_id": chunk.chunk_index,
            "distance": chunk_distance,
            "document_id": document.id,
            "filename": document.filename,
            "chunk": LCDocument(
                page_content=chunk.content,
                metadata={
                    **(chunk.chunk_metadata or {}),
                    "chunk_id": chunk.chunk_id,
                    "document_id": document.id,
                    "filename": document.filename,
                },
            ),
            "database_chunk_id": chunk.id,
        })

    return results


# ============================================================
# 4. POSTGRESQL FULL-TEXT SEARCH
# ============================================================

def keyword_search(
    query: str,
    db: Session,
    user_id: str,
    candidate_k: int,
    document_id: str | None = None,
):
    """
    Retrieve chunks using PostgreSQL full-text search.

    plainto_tsquery:
        Converts normal user questions into searchable terms.

    ts_rank_cd:
        Calculates the relevance of matching chunks.
        Higher score means better keyword relevance.
    """

    if candidate_k < 1:
        raise ValueError("candidate_k must be at least 1.")

    # Extract meaningful words from the user's question.
    keywords = re.findall(r"[a-zA-Z]+", query.lower())

    # Remove common words that don't help document retrieval.
    stop_words = {
        "which", "what", "where", "when", "who",
        "why", "how", "is", "are", "was", "were",
        "the", "a", "an", "and", "or", "of", "in",
        "on", "to", "for", "has", "have", "had",
        "does", "do", "did", "with", "by", "from",
        "each", "based", "there"
    }

    keywords = [
        word for word in keywords
        if word not in stop_words
    ]

    # Remove duplicate words while preserving their order.
    keywords = list(dict.fromkeys(keywords))

    if not keywords:
        return []

    # Build an OR-based PostgreSQL full-text query.
    search_text = " | ".join(keywords)

    search_query = func.to_tsquery(
        "english",
        search_text,
    )
    rank_score = func.ts_rank_cd(
        DocumentChunk.search_vector,
        search_query,
    )

    statement = (
        select(
            DocumentChunk,
            Document,
            rank_score.label("rank_score"),
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .where(
            Document.user_id == user_id,
            DocumentChunk.search_vector.op("@@")(
                search_query
            ),
        )
    )

    if document_id is not None:
        statement = statement.where(
            Document.id == document_id
        )

    statement = (
        statement
        .order_by(rank_score.desc())
        .limit(candidate_k)
    )

    rows = db.execute(statement).all()

    results = []

    for rank, row in enumerate(rows, start=1):

        chunk = row[0]
        document = row[1]
        score = float(row[2])

        results.append({
            "rank": rank,
            "index_id": chunk.chunk_index,
            "keyword_score": score,
            "document_id": document.id,
            "filename": document.filename,
            "chunk": LCDocument(
                page_content=chunk.content,
                metadata={
                    **(chunk.chunk_metadata or {}),
                    "chunk_id": chunk.chunk_id,
                    "document_id": document.id,
                    "filename": document.filename,
                },
            ),
            "database_chunk_id": chunk.id,
        })

    return results


# ============================================================
# 5. TABLE-AWARE CANDIDATE RETRIEVAL
# ============================================================

def table_search(
    db: Session,
    user_id: str,
    candidate_k: int,
    document_id: str | None = None,
):
    """
    Retrieve stored table chunks as additional candidates.

    This improves recall for questions asking about:
    - Tables
    - Rows and columns
    - Categories
    - Tabular values

    Table chunks are candidates only.
    Cohere reranking still determines relevance.
    """

    if candidate_k < 1:
        raise ValueError("candidate_k must be at least 1.")

    statement = (
        select(
            DocumentChunk,
            Document,
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .where(
            Document.user_id == user_id,
            DocumentChunk.chunk_metadata["chunk_type"].astext
            == "table",
        )
    )

    if document_id is not None:
        statement = statement.where(
            Document.id == document_id
        )

    statement = (
        statement
        .order_by(DocumentChunk.chunk_index)
        .limit(candidate_k)
    )

    rows = db.execute(statement).all()

    results = []

    for rank, row in enumerate(rows, start=1):

        chunk = row[0]
        document = row[1]

        results.append({
            "rank": rank,
            "index_id": chunk.chunk_index,
            "distance": None,
            "keyword_score": None,
            "document_id": document.id,
            "filename": document.filename,
            "chunk": LCDocument(
                page_content=chunk.content,
                metadata={
                    **(chunk.chunk_metadata or {}),
                    "chunk_id": chunk.chunk_id,
                    "document_id": document.id,
                    "filename": document.filename,
                },
            ),
            "database_chunk_id": chunk.id,
        })

    return results


# ============================================================
# END TABLE-AWARE CANDIDATE RETRIEVAL
# ============================================================

# ============================================================
# 5. RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    semantic_results: list,
    keyword_results: list,
    k: int = RRF_K,
):
    """
    Combine rankings from multiple semantic and keyword searches.

    Each query contributes independently to a chunk's RRF score.
    """

    fused_results = {}

    def add_results(results):

        for result in results:

            chunk_id = result["database_chunk_id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                }

            fused_results[chunk_id]["rrf_score"] += (
                1.0 / (k + result["rank"])
            )

    add_results(semantic_results)
    add_results(keyword_results)

    results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return results
# ============================================================
# 6. TEXT NORMALIZATION
# ============================================================

def normalize_chunk_text(text: str) -> str:
    """
    Normalize chunk text for duplicate detection.
    """

    import re

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)

    return text.strip()


# ============================================================
# 7. DUPLICATE CHUNK DETECTION
# ============================================================

def is_duplicate_chunk(
    candidate_text: str,
    accepted_texts: list[str],
) -> bool:
    """
    Avoid returning nearly identical chunks.
    """

    from difflib import SequenceMatcher

    candidate = normalize_chunk_text(candidate_text)

    if not candidate:
        return True

    for accepted_text in accepted_texts:

        accepted = normalize_chunk_text(accepted_text)

        if not accepted:
            continue

        similarity = SequenceMatcher(
            None,
            candidate,
            accepted,
        ).ratio()

        if similarity >= DUPLICATE_SIMILARITY_THRESHOLD:
            return True

    return False


# ============================================================
# 8. COHERE RERANKING
# ============================================================

def rerank_candidates(
    query: str,
    candidates: list,
    k: int = 3,
    min_relevance_score: float = MIN_RELEVANCE_SCORE,
):
    """
    Rerank hybrid-search candidates using Cohere.

    PostgreSQL retrieves candidates.
    Cohere determines their final relevance to the question.
    """

    if not candidates:
        return []

    if k < 1:
        raise ValueError("k must be at least 1.")

    candidate_documents = []
    results_by_key = {}

    # Create LangChain documents for Cohere reranking.
    for position, result in enumerate(candidates):

        retrieval_key = f"candidate-{position}"

        chunk = result["chunk"]

        rerank_document = LCDocument(
            page_content=chunk.page_content,
            metadata={
                **chunk.metadata,
                "_docmind_retrieval_key": retrieval_key,
            },
        )

        candidate_documents.append(rerank_document)

        results_by_key[retrieval_key] = result

    # Initialize Cohere reranker.
    reranker = CohereRerank(
        model=RERANK_MODEL,
        top_n=len(candidate_documents),
    )

    reranked_documents = reranker.compress_documents(
        documents=candidate_documents,
        query=query,
    )
    print("\n========== COHERE RERANK RESULTS ==========")

    for doc in reranked_documents:
        print("Chunk ID:", doc.metadata.get("chunk_id"))
        print("Section:", doc.metadata.get("section"))
        print("Relevance score:", doc.metadata.get("relevance_score"))
        print("Content:", doc.page_content[:500])
        print("------------------------------------------")

    accepted_results = []
    accepted_texts = []

    for reranked_document in reranked_documents:

        retrieval_key = reranked_document.metadata.get(
            "_docmind_retrieval_key"
        )

        original = results_by_key.get(retrieval_key)

        if original is None:
            continue

        raw_score = reranked_document.metadata.get(
            "relevance_score"
        )

        if raw_score is None:
            continue

        try:
            relevance_score = float(raw_score)
        except (TypeError, ValueError):
            continue

        # Ignore weakly relevant chunks.
        if relevance_score < min_relevance_score:
            continue

        chunk = original["chunk"]

        # Remove near-duplicate evidence.
        if is_duplicate_chunk(
            chunk.page_content,
            accepted_texts,
        ):
            continue

        accepted_results.append({
            "rank": len(accepted_results) + 1,
            "index_id": original["index_id"],
            "distance": original.get("distance"),
            "keyword_score": original.get("keyword_score"),
            "rrf_score": original["rrf_score"],
            "relevance_score": relevance_score,
            "document_id": original["document_id"],
            "filename": original["filename"],
            "chunk": chunk,
            "database_chunk_id": original["database_chunk_id"],
        })

        accepted_texts.append(chunk.page_content)

        if len(accepted_results) >= k:
            break

    return accepted_results


# ============================================================
# 9. DOMAIN-INDEPENDENT QUESTION COMPLEXITY DETECTION
# ============================================================

def is_complex_question(query: str) -> bool:
    """
    Detect questions that may need evidence from
    multiple document chunks or sections.

    Does not depend on a specific business domain.

    Examples:
        Healthcare: symptoms, diagnosis and treatment
        Banking: loan amount, interest and repayment
        Legal: clauses, obligations and exceptions
        Business: performance, risks and initiatives
    """

    query_lower = query.lower().strip()

    # Multiple requested requirements
    conjunction_count = len(
        re.findall(
            r"\b(and|also|along with|as well as|plus)\b",
            query_lower,
        )
    )

    # Comparison or relationship questions
    comparison_patterns = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifference\b",
        r"\brelationship\b",
        r"\bbetween\b",
        r"\bacross\b",
        r"\brespectively\b",
    ]

    has_comparison = any(
        re.search(pattern, query_lower)
        for pattern in comparison_patterns
    )

    # Questions requesting several pieces of information
    multi_detail_patterns = [
        r"\blist all\b",
        r"\bidentify\b",
        r"\bincluding\b",
        r"\bwith details\b",
        r"\bbased on\b",
        r"\bwhat are\b",
    ]

    multi_detail_matches = sum(
        bool(re.search(pattern, query_lower))
        for pattern in multi_detail_patterns
    )

    return (
        conjunction_count >= 1
        or has_comparison
        or multi_detail_matches >= 2
    )


# ============================================================
# 10. PUBLIC HYBRID RETRIEVAL FUNCTION
# ============================================================
def retrieve_documents(
    query: str,
    db: Session,
    user_id: str,
    k: int = 3,
    document_id: str | None = None,
    chat_model=None,
):
    """
    Complete DocMind hybrid retrieval pipeline.

    Flow:

        User question
             |
             v
        Question complexity detection
             |
             v
        Cohere query embedding
             |
             v
        PostgreSQL semantic search
             |
             +----------------------+
             |                      |
             v                      v
        pgvector search       Full-text search
             |                      |
             +----------+-----------+
                        |
                        v
                  RRF fusion
                        |
                        v
                 Cohere reranking
                        |
                        v
                 Final relevant chunks
    """

    query = query.strip()

    if not query:
        return []

    if not user_id:
        raise ValueError(
            "User ID is required for secure retrieval."
        )

    if k < 1:
        raise ValueError(
            "k must be at least 1."
        )

    # --------------------------------------------------------
    # STEP 1: DETECT QUESTION COMPLEXITY
    # --------------------------------------------------------

    cross_table_question = is_complex_question(query)
    sub_queries = []

    if cross_table_question and chat_model is not None:
        sub_queries = decompose_query(
            query=query,
            chat_model=chat_model,
        )

    print("Decomposed questions:", sub_queries)
    # Normal questions retain the default top-k.
    # Complex questions receive more evidence candidates.
    rerank_k = max(k, 8) if cross_table_question else k

    # Lower the threshold for complex questions so that
    # relevant supporting chunks are not discarded too early.
    rerank_min_score = (
        0.000001
        if cross_table_question
        else MIN_RELEVANCE_SCORE
    )

    print("\n========== QUESTION ANALYSIS ==========")
    print("User question:", query)
    print("Complex question:", cross_table_question)
    print("Requested final k:", k)
    print("Reranking k:", rerank_k)
    print("Reranking minimum score:", rerank_min_score)

    # --------------------------------------------------------
    # STEP 2: DETERMINE CANDIDATE COUNT
    # --------------------------------------------------------

    candidate_k = max(
        rerank_k * DEFAULT_CANDIDATE_MULTIPLIER,
        10,
    )

    print("\nStarting PostgreSQL hybrid retrieval...")
    print("Candidate limit:", candidate_k)

    # --------------------------------------------------------
    # STEP 3: TEMPORARY DEBUG - STORED CHUNKS
    # --------------------------------------------------------

    if document_id:

        stored_chunks = get_document_chunks(
            document_id=document_id,
            db=db,
            user_id=user_id,
        )

        print("\n========== ALL STORED DOCUMENT CHUNKS ==========")
        print("Total stored chunks:", len(stored_chunks))

        for item in stored_chunks:

            print("\n----------------------------------------")
            print("Chunk ID:", item["chunk_id"])
            print("Pages:", item["pages"])
            print("Content:")
            print(item["content"])

        print("\n========== END STORED CHUNKS ==========")

    # --------------------------------------------------------
    # STEP 4: BUILD RETRIEVAL QUERIES
    # --------------------------------------------------------

    retrieval_queries = [query]

    if sub_queries:
        retrieval_queries.extend(sub_queries)

    # Remove duplicate questions while preserving order.
    retrieval_queries = list(dict.fromkeys(retrieval_queries))

    print("\nRetrieval queries:", retrieval_queries)


    # --------------------------------------------------------
    # STEP 5: MULTI-QUERY HYBRID RETRIEVAL
    # --------------------------------------------------------

    semantic_results = []
    keyword_results = []

    for search_query in retrieval_queries:

        print("\nSearching:", search_query)

        semantic_matches = semantic_search(
            query=search_query,
            db=db,
            user_id=user_id,
            candidate_k=candidate_k,
            document_id=document_id,
        )

        keyword_matches = keyword_search(
            query=search_query,
            db=db,
            user_id=user_id,
            candidate_k=candidate_k,
            document_id=document_id,
        )

        semantic_results.extend(semantic_matches)
        keyword_results.extend(keyword_matches)

    print("Semantic candidates:", len(semantic_results))
    print("Keyword candidates:", len(keyword_results))
    # --------------------------------------------------------
    # STEP 6: TABLE-AWARE CANDIDATE RETRIEVAL
    # --------------------------------------------------------

    table_question = bool(
        re.search(
            r"\b(table|tables|row|rows|column|columns|"
            r"category|categories|tabular)\b",
            query,
            re.IGNORECASE,
        )
    )

    table_results = []

    if table_question:

        table_results = table_search(
            db=db,
            user_id=user_id,
            candidate_k=candidate_k,
            document_id=document_id,
        )

        # Avoid adding chunks already present in keyword results.
        existing_keyword_ids = {
            item["database_chunk_id"]
            for item in keyword_results
        }

        additional_rank = candidate_k

        for item in table_results:

            if item["database_chunk_id"] in existing_keyword_ids:
                continue

            additional_rank += 1
            item["rank"] = additional_rank

            keyword_results.append(item)

        print(
            "Additional table candidates:",
            len(table_results),
        )

    # --------------------------------------------------------
    # STEP 7: RECIPROCAL RANK FUSION
    # --------------------------------------------------------

    fused_results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
    )

    print(
        "Fused candidates:",
        len(fused_results),
    )

    # Display candidates before reranking.
    display_results(fused_results)

    if not fused_results:
        print("No candidates available for reranking.")
        return []

    # --------------------------------------------------------
    # STEP 8: COHERE RERANKING
    # --------------------------------------------------------

    final_results = rerank_candidates(
        query=query,
        candidates=fused_results,
        k=rerank_k,
        min_relevance_score=rerank_min_score,
    )

    print(
        "\nFinal reranked results:",
        len(final_results),
    )

    # --------------------------------------------------------
    # STEP 9: RETURN FINAL EVIDENCE
    # --------------------------------------------------------

    return final_results
# ============================================================
# 10. GET ALL CHUNKS FROM A DOCUMENT
# ============================================================

def get_document_chunks(
    document_id: str,
    db: Session,
    user_id: str,
):
    """
    Retrieve all text chunks from a document.

    Ownership is checked through the documents table.
    """

    if not document_id:
        raise ValueError("Document ID is required.")

    if not user_id:
        raise ValueError("User ID is required.")

    statement = (
        select(
            DocumentChunk,
            Document,
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id,
        )
        .where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        .order_by(DocumentChunk.chunk_index)
    )

    rows = db.execute(statement).all()

    if not rows:
        # Distinguish between an inaccessible document and
        # a document that exists but has no chunks.
        document = db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == user_id,
            )
        )

        if document is None:
            raise ValueError(
                f"Document not found: {document_id}"
            )

        return []

    chunks = []

    for chunk, document in rows:

        metadata = chunk.chunk_metadata or {}

        chunks.append({
            "document_id": document.id,
            "filename": document.filename,
            "chunk_id": chunk.chunk_id,
            "pages": metadata.get("pages"),
            "content": chunk.content,
        })

    return chunks


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

def display_results(results):
    """
    Print retrieval results in a readable format.
    """

    print("\n" + "=" * 60)
    print("DOCMIND POSTGRESQL HYBRID SEARCH RESULTS")
    print("=" * 60)

    if not results:
        print("No relevant chunks found.")
        return

    for result in results:

        chunk = result["chunk"]

        print(f"\nRank: {result['rank']}")
        print(f"Document: {result['filename']}")
        print(f"Document ID: {result['document_id']}")

        print(
            "Chunk ID:",
            chunk.metadata.get("chunk_id"),
        )

        print(
            "Cosine distance:",
            result.get("distance"),
        )

        print(
            "Keyword score:",
            result.get("keyword_score"),
        )

        print(
            "RRF score:",
            result.get("rrf_score"),
        )

        print(
            "Cohere relevance:",
            result.get("relevance_score"),
        )

        print(
            "Pages:",
            chunk.metadata.get("pages"),
        )

        print("Content:")
        print(chunk.page_content[:500])

        print("-" * 60)

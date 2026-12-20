
from backend.vector_store import retrieve_candidates
from langchain_cohere import CohereRerank
from langchain_core.documents import Document

RESUME_DOC_ID = "33e85302223c4c488f0184bdd9d03c83"

QUESTIONS = [
    "Identify the project sections in this resume. "
    "Return projects such as Agentic AI Document Assistant "
    "and Radar Data Analysis Software Tool. "
    "Do not treat skills, certifications, or work experience "
    "as projects."
]

def compare_thresholds(results):
    thresholds = [0.0, 0.001, 0.005, 0.01, 0.02, 0.10]

    print("\nTHRESHOLD COMPARISON")

    for threshold in thresholds:
        kept = [
            result
            for result in results
            if result.get("relevance_score", -1) >= threshold
        ]

        print(f"\nThreshold: {threshold:.3f}")
        print(f"Chunks kept: {len(kept)}")

        for result in kept:
            chunk = result["chunk"]
            print(
                f"  {chunk.metadata.get('chunk_id')} | "
                f"{chunk.metadata.get('section')} | "
                f"{result['relevance_score']:.6f}"
            )
            
def print_dense_results(candidates, limit=5):
    """Print the most relevant candidates returned by dense retrieval."""

    print(f"\nDense retrieval: {len(candidates)} candidates")

    for rank, candidate in enumerate(candidates[:limit], start=1):
        # The candidate is a dictionary. The LangChain Document
        # is nested inside the dictionary under the key "chunk".
        document = candidate["chunk"]
        metadata = document.metadata

        chunk_id = metadata.get("chunk_id", "Unknown")
        section = metadata.get("section", "Unknown")
        distance = candidate.get("distance")

        print(f"\n{rank}. Chunk: {chunk_id}")
        print(f"   Section: {section}")
        print(f"   Distance: {distance}")
        # print(f"   Text: {document.page_content[:250]}")
        print(f"   Full text:\n{document.page_content}")

def print_reranked_results(results, limit=5):
    """Inspect reranked results without assuming their object structure."""

    print("\nRERANKED RESULTS")

    if not results:
        print("No reranked results returned.")
        return

    print("\nDEBUG: First reranked result")
    print("Type:", type(results[0]))
    print("Content:", repr(results[0])[:1500])

    print(f"\nShowing up to {limit} results:")

    for rank, result in enumerate(results[:limit], start=1):
        # Support common result formats while we inspect the real output.
        if isinstance(result, dict):
            document = result.get("chunk") or result.get("document")
            score = result.get("relevance_score", result.get("score"))

            if document is None and "page_content" in result:
                text = result["page_content"]
                metadata = result.get("metadata", {})
            elif document is not None:
                text = document.page_content
                metadata = document.metadata
            else:
                text = ""
                metadata = {}

        else:
            # LangChain Document objects store text and metadata here.
            text = getattr(result, "page_content", "")
            metadata = getattr(result, "metadata", {})
            score = metadata.get("relevance_score", metadata.get("score"))

        chunk_id = metadata.get("chunk_id", "Unknown")
        section = metadata.get("section", "Unknown")

        print(f"\n{rank}. Chunk: {chunk_id}")
        print(f"   Section: {section}")
        print(f"   Score: {score}")
        print(f"   Text: {text[:250]}")


def diagnose_raw_reranker(question, candidates):
    rerank_documents = []

    for candidate in candidates:
        chunk = candidate["chunk"]

        rerank_documents.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    **chunk.metadata,
                    "chunk_id": chunk.metadata.get("chunk_id", "Unknown"),
                    "section": chunk.metadata.get("section", "Unknown"),
                },
            )
        )

    reranker = CohereRerank(
        model="rerank-english-v3.0",
        top_n=len(rerank_documents),
    )

    results = reranker.compress_documents(
        documents=rerank_documents,
        query=question,
    )

    print("\nRAW COHERE RERANKER OUTPUT")
    print("(Before DocMind threshold and duplicate filtering)")

    for rank, doc in enumerate(results, start=1):
        print(
            f"\n{rank}. "
            f"Chunk: {doc.metadata.get('chunk_id', 'Unknown')} | "
            f"Section: {doc.metadata.get('section', 'Unknown')} | "
            f"Score: {doc.metadata.get('relevance_score')}"
        )
        print(f"   Text: {doc.page_content[:250]}")

def diagnose_broad_queries():
    """Compare dense candidates and reranked results for broad questions."""

    for question in QUESTIONS:
        print("\n" + "=" * 60)
        print("Question:", question)

        # Step 1: Retrieve candidate chunks using FAISS.
        candidates = retrieve_candidates(
            query=question,
            candidate_k=15,
            document_id=RESUME_DOC_ID,
        )

        # Step 2: Print what dense retrieval actually found.
        print_dense_results(candidates, limit=15)
        # Step 3: Rerank those candidates.
        # A zero threshold is for diagnosis only; it is not a
        # recommendation to change the production threshold.


        diagnose_raw_reranker(question, candidates)
        
if __name__ == "__main__":
    diagnose_broad_queries()

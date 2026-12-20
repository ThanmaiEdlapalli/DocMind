
import os
import math

from dotenv import load_dotenv
from docling.document_converter import DocumentConverter
from langchain_cohere import CohereEmbeddings

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption

from backend.normalizer import (
    normalize_document,
    clean_normalized_elements,
)
from backend.chunker import create_chunks


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "embed-english-v3.0"

EXPECTED_EMBEDDING_DIMENSION = 1024

EMBEDDING_BATCH_SIZE = 32


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

cohere_api_key = os.getenv("COHERE_API_KEY")

if not cohere_api_key:
    raise ValueError(
        "COHERE_API_KEY was not found. "
        "Please check your .env file."
    )


# ============================================================
# EMBEDDING MODEL
# ============================================================

embedding_model = CohereEmbeddings(
    model=MODEL_NAME,
    cohere_api_key=cohere_api_key,
)


# ============================================================
# LOAD AND CHUNK PDF
# ============================================================

def load_chunks(pdf_path: str):
    """
    Extract, normalize, clean and chunk a PDF.
    """

    print("Loading PDF with Docling...")

    pipeline_options = PdfPipelineOptions()

    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    result = converter.convert(pdf_path)

    print("PDF extraction complete.")

    normalized_elements = normalize_document(
        result.document
    )

    print(
        "Raw normalized elements:",
        len(normalized_elements),
    )

    normalized_elements = clean_normalized_elements(
        normalized_elements
    )

    print(
        "Cleaned normalized elements:",
        len(normalized_elements),
    )

    chunks = create_chunks(
        normalized_elements
    )

    print("Chunks created:", len(chunks))

    return chunks


# ============================================================
# VALIDATE EMBEDDING INPUTS
# ============================================================

def validate_chunks(chunks):
    """
    Validate chunk objects before sending text to Cohere.
    """

    if not chunks:
        raise ValueError(
            "Cannot generate embeddings: no chunks provided."
        )

    texts = []

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk.page_content, str):
            raise TypeError(
                f"Chunk {index} does not contain string text."
            )

        text = chunk.page_content.strip()

        if not text:
            raise ValueError(
                f"Chunk {index} contains empty text."
            )

        texts.append(text)

    return texts


# ============================================================
# VALIDATE GENERATED VECTORS
# ============================================================

def validate_vectors(vectors, expected_count):
    """
    Validate embedding count, dimensions and numerical values.
    """

    if len(vectors) != expected_count:
        raise ValueError(
            f"Expected {expected_count} vectors, "
            f"received {len(vectors)}."
        )

    for index, vector in enumerate(vectors):

        if len(vector) != EXPECTED_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Vector {index} has dimension {len(vector)}. "
                f"Expected {EXPECTED_EMBEDDING_DIMENSION}."
            )

        if not all(math.isfinite(value) for value in vector):
            raise ValueError(
                f"Vector {index} contains NaN or infinity."
            )


# ============================================================
# CREATE DOCUMENT EMBEDDINGS
# ============================================================

def create_embeddings(chunks):
    """
    Generate document embeddings in controlled batches.

    One output vector corresponds to one input chunk.
    """

    texts = validate_chunks(chunks)

    vectors = []

    total_chunks = len(texts)

    print(
        f"Generating embeddings for {total_chunks} chunks..."
    )

    for start in range(
        0,
        total_chunks,
        EMBEDDING_BATCH_SIZE,
    ):

        end = min(
            start + EMBEDDING_BATCH_SIZE,
            total_chunks,
        )

        batch = texts[start:end]

        print(
            f"Embedding batch: {start + 1}-{end} "
            f"of {total_chunks}"
        )

        try:
            batch_vectors = embedding_model.embed_documents(
                batch
            )

        except Exception as exc:
            raise RuntimeError(
                f"Embedding generation failed for batch "
                f"{start + 1}-{end}."
            ) from exc

        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                "Embedding count does not match batch size."
            )

        vectors.extend(batch_vectors)

    validate_vectors(
        vectors,
        expected_count=total_chunks,
    )

    print("Embedding generation completed.")

    return vectors


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    chunks = load_chunks("docmind_test.pdf")

    print()
    print("=" * 60)
    print("DOCMIND EMBEDDING PIPELINE")
    print("=" * 60)

    print("Number of chunks:", len(chunks))

    vectors = create_embeddings(chunks)

    print("Number of vectors:", len(vectors))

    if vectors:

        print(
            "Vector dimension:",
            len(vectors[0]),
        )

        print(
            "Vector type:",
            type(vectors[0]),
        )

        print(
            "Chunks == Vectors:",
            len(chunks) == len(vectors),
        )

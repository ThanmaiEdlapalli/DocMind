# DocMind - AI-Powered Document Intelligence

DocMind is an AI-powered document assistant for uploading PDFs, asking questions, and receiving answers grounded in document content.

## Features
- User registration and JWT authentication
- Argon2 password hashing
- PDF upload and management
- PDF extraction using Docling and RapidOCR
- Document cleaning, normalization and chunking
- Cohere embeddings
- PostgreSQL with pgvector
- Hybrid vector and full-text retrieval
- Reciprocal Rank Fusion (RRF)
- Cohere reranking
- Context-grounded question answering
- Source references
- Document conversations and summarization

## Architecture
```mermaid
flowchart TD
A[User] --> B[Streamlit Frontend]
B --> C[FastAPI Backend]
C --> D[JWT and Argon2 Authentication]
C --> E[Docling and RapidOCR PDF Processing]
E --> F[Cleaning and Chunking]
F --> G[Cohere Embeddings]
G --> H[PostgreSQL and pgvector]
H --> I[Vector Search]
H --> J[Full Text Search]
I --> K[RRF Fusion]
J --> K
K --> L[Cohere Reranking]
L --> M[Cohere LLM]
M --> N[Grounded Answer with Sources]
```

## Technology Stack
| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | PostgreSQL |
| Vector Search | pgvector |
| ORM | SQLAlchemy |
| Embeddings | Cohere embed-english-v3.0 |
| Reranking | Cohere rerank-english-v3.0 |
| LLM | Cohere command-a-03-2025 |
| PDF Processing | Docling, RapidOCR |
| Authentication | JWT, Argon2 |
| Language | Python |

## Local Setup
```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
streamlit run frontend/app.py
```

## Configuration
Configure DATABASE_URL, COHERE_API_KEY, JWT_SECRET_KEY and other required settings in your local .env file. Never commit real credentials.

## License
For learning and portfolio demonstration.

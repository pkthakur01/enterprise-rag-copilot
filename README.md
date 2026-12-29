# Enterprise RAG Copilot

AI-assisted PSStack portfolio prototype for hybrid retrieval and grounded question answering. Uses a small persistent SQLite vector index, optional OpenAI embeddings/generation, and an experimental Qdrant REST adapter. Synthetic data only.

```mermaid
flowchart LR
  D[Documents] --> C[Overlapping chunks]
  C --> E[Embedding adapter]
  E --> S[SQLite vector and text store]
  Q[Question] --> L[Lexical ranking]
  Q --> V[Vector ranking]
  S --> L
  S --> V
  V --> F[Reciprocal rank fusion]
  L --> F
  F --> G[Optional LLM and citation validation]
```

## Local quick start

Python 3.12 recommended. Create a virtual environment, then:

```bash
pip install -r requirements.txt
python -m unittest -v
uvicorn app:app --port 8000
curl -X POST http://localhost:8000/v1/documents -H "Content-Type: application/json" -d '{"id":"refund","text":"Refund requests must be filed within thirty days of purchase."}'
curl -X POST http://localhost:8000/v1/query -H "Content-Type: application/json" -d '{"question":"How many days for refund?"}'
```

Interactive docs: http://localhost:8000/docs. To persist the database elsewhere, set RAG_DB to a writable file path.

## Optional integrations

- OPENAI_EMBEDDING_MODEL and OPENAI_API_KEY: switch from deterministic hashed lexical vectors to genuine model embeddings. Reingest documents when switching profiles. The model and key must be valid for your account.
- OPENAI_MODEL plus OPENAI_API_KEY: enables generation when the query body includes "generate": true. Retrieval-only is the default. Only use content you are authorized to send to OpenAI.
- QDRANT_URL and optional QDRANT_API_KEY: experimental search adapter for a dedicated development Qdrant instance. Each query uploads the current indexed snapshot to a uniquely named temporary collection, searches it, then deletes it. It is deliberately not a scalable production index. In a dedicated local Docker setup, run Qdrant separately on port 6333 and set QDRANT_URL=http://localhost:6333. Never point this adapter at a production cluster.
- Never commit credentials.

## Design and limitations

Reciprocal rank fusion combines lexical term-frequency and cosine rankings without equating unlike scores. Hashed vectors are deterministic token features, not semantic embeddings; true semantic search needs the optional model. The SQLite index is limited to 500 chunks and persists across process restarts. A positive lexical/vector match is not proof of relevance. Source-ID membership is checked but factual entailment is not verified. API key access and live Qdrant/provider integration are not established by offline tests. No authentication, tenant ACLs, background indexing, production rate limits or deployment. Future work: stable Qdrant collections, incremental indexing, reranking, calibrated abstention and integration with the evaluation framework.

# Retrieval-Augmented Generation (RAG)

## Overview

The RAG component of Ecosystem Sandbox provides
scientific evidence for ecosystem-related questions
using multilingual embeddings and FAISS.

## Knowledge Base Statistics

| Metric | Value |
|---|---:|
| Total documents | 35 |
| Scientific documents | 30 |
| Species documents | 5 |
| Total chunks | 1896 |
| Indexed vectors | 1896 |
| Embedding dimensions | 384 |
| Embedding time (seconds) | 690.514943489 |

## Technical Configuration

| Parameter | Value |
|---|---|
| Embedding model | intfloat/multilingual-e5-small |
| Index type | IndexFlatIP |
| Similarity | cosine |
| Chunk size | 250 tokens |
| Chunk overlap | 40 tokens |
| Device | cpu |

## Pipeline

1. Scientific document collection.
2. Document cleaning and normalization.
3. Duplicate removal.
4. GBIF species record integration when available.
5. Token-based document chunking.
6. Multilingual embedding generation.
7. FAISS vector indexing.
8. Semantic information retrieval.
9. Scientific context and source extraction.
10. Language model integration.

## Data Sources

- Europe PMC.
- Global Biodiversity Information Facility (GBIF).

## Repository Files

- data/processed/rag/biodiversity.faiss
- data/processed/rag/chunks.jsonl
- data/processed/rag/config.json
- data/processed/rag/corpus_audit.csv
- src/rag/retriever.py
- evaluation/rag_evaluation.csv
- evaluation/rag_query_statistics.csv

## Integration

The RAG component operates independently of the
fine-tuning process and provides scientific context
to the Qwen3-0.6B language model.

## Limitations

- Limited scientific and geographical coverage.
- Document categories require thematic verification.
- Semantic similarity does not guarantee factual accuracy.
- Retrieved evidence requires relevance assessment.
- GBIF occurrence records are not population estimates.
- Third-party data retains its original licenses.

## Development Environment

- Google Colab
- Python
- Sentence Transformers
- FAISS
- NumPy
- Pandas

Developed for the CRBDS 2026 Hackathon.

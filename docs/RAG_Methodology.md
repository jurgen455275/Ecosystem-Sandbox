# Retrieval-Augmented Generation (RAG)

## Overview

The RAG component of Ecosystem Sandbox provides
scientific evidence for ecosystem-related questions
using multilingual embeddings and FAISS.

## Knowledge Base Statistics

Index rebuilt on 2026-12-11 with `src/rag/build_index.py`.

| Metric | Value |
|---|---:|
| Total documents | 29 |
| Scientific documents (Europe PMC) | 18 (12 excluded, see below) |
| Species documents (GBIF) | 5 |
| Documents from `data/raw/` | 6 (the 3 interviews are excluded) |
| Total chunks | 1695 |
| Indexed vectors | 1695 |
| Embedding dimensions | 384 |
| Embedding time (seconds, local CPU) | 176 |

Each rebuild first copies the current index into `data/processed/rag_previous/`.

## Technical Configuration

| Parameter | Value |
|---|---|
| Embedding model | intfloat/multilingual-e5-small |
| Index type | IndexFlatIP |
| Similarity | cosine |
| Chunk size | 250 tokens, cut at word boundaries |
| Chunk overlap | 40 tokens |
| Markdown sources | one chunk group per `##` section |
| Passage format | `passage: <title> — <section>\n<text>` |
| Query format | `query: <question>` |
| Search | hybrid: embeddings + BM25 keywords, merged with RRF (k = 60) |
| BM25 | k1 = 1.5, b = 0.75, over title + section + text; accent-free terms, plural "s" dropped, cut to 5 letters |
| Device | cpu |
| Minimum similarity (app default) | 0.82 |

## Rebuilding the Index

```bash
python -m src.rag.build_index
```

Run it from the project root. What goes into the index is defined in
`src/rag/corpus.json`:

- `excluded_documents`: papers left out, each with its reason.
- `raw_documents`: files from `data/raw/` with their metadata. Markdown files
  with `"split": "sections"` are chunked per `##` section.

Inputs are `data/processed/documents.jsonl` (papers),
`data/processed/gbif_documents.jsonl` (species) and `data/raw/`.

## Retrieval Rules

0. **Hybrid ranking.** Every chunk gets an embedding rank and, if it
   shares a term with the question, a BM25 rank. They are combined with
   reciprocal rank fusion, so literal words such as "dorado", "Huetar"
   or "carablanca" count, and not only semantic similarity.
1. **Similarity cutoff (0.82),** applied to the embedding cosine and not
   to the fused score. A keyword match alone cannot bring in an off-topic
   chunk. e5 scores are compressed. On the test
   questions, relevant top hits scored 0.837–0.889, while the off-topic
   question "¿Cómo reparar un motor de automóvil?" scored 0.801. Below the
   cutoff the model is told that there is no evidence. The margin is small
   and rests on 6 questions, so the cutoff should be rechecked once the
   `relevant` column of `evaluation/rag_evaluation.csv` is labeled.
2. **GBIF only when the species is named.** GBIF chunks are short and
   generic ("Species occurrence records in Costa Rica..."), so they matched
   any question mentioning Costa Rica. Such a chunk is used only when the
   question names its common name, scientific name or genus.
3. **At most 2 chunks per document** among the top results.

## Excluded Documents

Twelve papers were removed because they are not about Costa Rican ecology,
or because they mislead retrieval. One example is a 37 640-word list of
Mexican orchid localities. Another is a Brazilian capuchin species that
the model confused with the Costa Rican white-faced capuchin. The full list
and the reasons are in `src/rag/corpus.json`.

The three interviews in `data/raw/` (Karen Mogensen, Jane Goodall, Steve
Irwin) are also kept out of the index. They are conversational, so their
chunks matched many questions and pulled answers into tangents. In one
test, a question about monkeys drifted to pizotes. They are still used in
the fine-tuning dataset.

## Prompt and Answer Handling (`src/chatbot.py`)

- With RAG on, earlier assistant answers are not sent to the model. Only
  the previous user question goes in, marked as context. Before this, a
  closing question about "pizoteles" from one answer reappeared in the
  next, unrelated answer.
- The closing offer that the fine-tuning taught the model ("¿Quieres
  saber...?", "¿Te gustaría...?") is removed from the end of answers. So
  are empty citations like "[Source ]".

## Data Sources

- Europe PMC.
- Global Biodiversity Information Facility (GBIF).
- Documents in `data/raw/`:
  - golden toad fact sheet
  - SINAC/PNUD wetland plant guide for Arenal-Huetar Norte
  - Ambientico 294
  - Nicoya Peninsula fauna
  - extinct animals
  - antibiotics

The licenses of the `data/raw/` documents are marked "por verificar" until
they are confirmed.

## Repository Files

- data/processed/rag/biodiversity.faiss
- data/processed/rag/chunks.jsonl
- data/processed/rag/config.json
- data/processed/rag/corpus_audit.csv
- data/processed/gbif_documents.jsonl
- src/rag/corpus.json
- src/rag/build_index.py
- src/rag/retriever.py
- evaluation/rag_evaluation.csv
- evaluation/rag_query_statistics.csv

## Integration

The RAG component operates independently of the
fine-tuning process and provides scientific context
to the Qwen3-0.6B language model.

## Limitations

- Limited scientific and geographical coverage.
- Semantic similarity does not guarantee factual accuracy. "¿Existe una
  rana dorada?" still ranks the golden silk spider and the red-eyed tree
  frog above the golden toad fact sheet (third), even with hybrid search.
  All three share "dorad"/"rana", and the question says "rana" while the
  species is a toad. "¿Hay un sapo dorado?" ranks the fact sheet first.
- The golden toad fact sheet does not say the species is extinct, and no
  other indexed document does either, so answers cannot report it.
- The model can still attribute information from one source to the place
  asked about. In one test it described the red-eyed tree frog from the
  Nicoya fauna list as Huetar Norte fauna.
- GBIF occurrence records are not population estimates.
- Third-party data retains its original licenses.

## Development Environment

- Google Colab (first index), local CPU (current index)
- Python
- Sentence Transformers
- FAISS
- pypdf

Developed for the CRBDS 2026 Hackathon.

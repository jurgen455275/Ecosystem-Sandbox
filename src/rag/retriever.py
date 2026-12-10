
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


class EcosystemRetriever:

    def __init__(self, rag_dir):

        self.rag_dir = Path(rag_dir)

        with open(
            self.rag_dir / "config.json",
            encoding="utf-8"
        ) as f:
            self.config = json.load(f)

        self.embedder = SentenceTransformer(
            self.config["embedding_model"],
            device="cpu"
        )

        self.index = faiss.read_index(
            str(self.rag_dir / "biodiversity.faiss")
        )

        with open(
            self.rag_dir / "chunks.jsonl",
            encoding="utf-8"
        ) as f:

            self.chunks = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

        assert self.index.ntotal == len(self.chunks)

        assert (
            self.index.d ==
            self.embedder.get_sentence_embedding_dimension()
        )


    def retrieve(self, query, top_k=3, min_score=None):

        if not query.strip() or top_k <= 0:
            return []

        if self.index.ntotal == 0:
            return []

        vector = self.embedder.encode(
            ["query: " + query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        scores, indices = self.index.search(
            vector,
            min(max(top_k * 5, 15), self.index.ntotal)
        )

        results = []
        document_counts = {}

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            if min_score is not None and score < min_score:
                continue

            chunk = self.chunks[idx]

            document_id = chunk["document_id"]

            count = document_counts.get(document_id, 0)

            if count >= 2:
                continue

            results.append({
                **chunk,
                "score": float(score)
            })

            document_counts[document_id] = count + 1

            if len(results) >= top_k:
                break

        return results


    def retrieve_context(self, question, top_k=3, min_score=None):

        results = self.retrieve(
            question,
            top_k,
            min_score
        )

        context_parts = []
        sources = []

        for i, result in enumerate(results, 1):

            context_parts.append(
                f"[Source {i}]\n"
                f"Title: {result['title']}\n"
                f"Content: {result['text']}"
            )

            sources.append({
                "source_id": i,
                "title": result["title"],
                "url": result.get("url"),
                "doi": result.get("doi"),
                "page": result.get("page"),
                "score": result["score"]
            })

        return "\n\n".join(context_parts), sources

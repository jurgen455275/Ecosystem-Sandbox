"""Hybrid retriever: multilingual-e5 embeddings + BM25 keyword search.

Dense search alone ranked a "golden" spider and the red-eyed tree frog
above the golden toad fact sheet for "¿existe una rana dorada?". BM25 gives
weight to the literal words ("dorad", "huetar"). The two rankings are
merged with reciprocal rank fusion (RRF). The similarity cutoff is still
applied to the embedding cosine, so a keyword match alone cannot bring in
an off-topic chunk.
"""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


RRF_K = 60          # standard RRF constant
KEYWORD_WEIGHT = 1.0  # weight of the BM25 ranking in the fusion
BM25_K1 = 1.5
BM25_B = 0.75
STEM_LENGTH = 5     # "dorado"/"dorada" -> "dorad", "monos"/"mono" -> "mono"

STOPWORDS = set("""
a al algo alguna algunas alguno algunos ante antes aqui asi aun cada como
con contra cual cuales cuando cuanta cuantas cuanto cuantos de del desde
donde dos el ella ellas ellos en entre era es esa esas ese eso esos esta
estan estas este esto estos existe existen fue fueron ha han hay hasta la
las le les lo los mas me mi mucho muy ni no nos o otra otras otro otros
para pero poco por porque puede pueden que quien se sea segun ser si sin
sobre son su sus tal tambien tan tiene tienen todo todos tu un una unas
uno unos usualmente y ya
the of and or in on at to for from by with is are was were be been it its
this that these those what which who how where when why do does there
""".split())


def _normalize(text):
    """Lowercase and strip accents, so "Lapa Roja" matches "lapa roja"."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _terms(text):
    """Keyword terms for BM25: accent-free words without stopwords, with a
    crude Spanish stem (plural "s" dropped, cut to STEM_LENGTH letters)."""
    terms = []
    for word in re.findall(r"[a-z0-9]+", _normalize(text)):
        if len(word) < 3 or word in STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        terms.append(word[:STEM_LENGTH])
    return terms


def _species_names(chunk):
    """Names that identify the species of a GBIF chunk.

    GBIF titles look like "Lapa roja - Ara macao (Linnaeus, 1758)":
    common name, then genus, species epithet and author.
    """
    common, _, scientific = chunk.get("title", "").partition(" - ")
    words = scientific.split()
    names = {common.strip()}
    if len(words) >= 2:
        names.add(f"{words[0]} {words[1]}")
    if words:
        names.add(words[0])
    return {_normalize(n) for n in names if n}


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

        # One regex per GBIF species, matched as whole words in the query
        self.species_patterns = {
            idx: re.compile(
                r"\b(" + "|".join(
                    re.escape(n) for n in sorted(names, key=len, reverse=True)
                ) + r")\b"
            )
            for idx, chunk in enumerate(self.chunks)
            if chunk.get("source") == "GBIF"
            for names in [_species_names(chunk)]
            if names
        }

        # Embeddings of all chunks, for exact cosine scores of any chunk
        self.vectors = self.index.reconstruct_n(0, self.index.ntotal)

        self._build_bm25()


    def _build_bm25(self):
        """Inverted index over title + section + text of every chunk."""
        self.postings = defaultdict(list)   # term -> [(chunk_idx, tf)]
        lengths = []
        for idx, chunk in enumerate(self.chunks):
            terms = _terms(" ".join(
                chunk.get(k) or "" for k in ("title", "section", "text")
            ))
            lengths.append(len(terms))
            for term, tf in Counter(terms).items():
                self.postings[term].append((idx, tf))
        self.doc_lengths = np.array(lengths, dtype="float32")
        self.avg_length = float(self.doc_lengths.mean()) if lengths else 0.0
        n = len(self.chunks)
        self.idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }


    def keyword_scores(self, query):
        """BM25 score of every chunk for the query."""
        scores = np.zeros(len(self.chunks), dtype="float32")
        for term in set(_terms(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in self.postings[term]:
                norm = BM25_K1 * (
                    1 - BM25_B + BM25_B * self.doc_lengths[idx] / self.avg_length
                )
                scores[idx] += idf * tf * (BM25_K1 + 1) / (tf + norm)
        return scores


    def _gbif_allowed(self, idx, normalized_query):
        """GBIF records are short and generic ("Species occurrence records
        in Costa Rica..."), so they match any question that mentions Costa
        Rica. Use one only when the question names its species."""
        pattern = self.species_patterns.get(idx)
        return pattern is None or bool(pattern.search(normalized_query))


    def retrieve(self, query, top_k=3, min_score=None):

        if not query.strip() or top_k <= 0:
            return []

        if self.index.ntotal == 0:
            return []

        vector = self.embedder.encode(
            ["query: " + query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")[0]

        # Dense ranking: cosine of every chunk (flat index, ~2000 vectors)
        dense = self.vectors @ vector
        dense_rank = np.empty(len(dense), dtype="int64")
        dense_rank[np.argsort(-dense)] = np.arange(1, len(dense) + 1)

        # Keyword ranking: only chunks that share at least one term
        keyword = self.keyword_scores(query)
        fused = 1.0 / (RRF_K + dense_rank)
        matched = np.flatnonzero(keyword > 0)
        if matched.size:
            order = matched[np.argsort(-keyword[matched])]
            fused[order] += KEYWORD_WEIGHT / (
                RRF_K + np.arange(1, order.size + 1)
            )

        normalized_query = _normalize(query)
        results = []
        document_counts = {}

        for idx in np.argsort(-fused):

            score = float(dense[idx])

            # The cutoff uses the embedding cosine, not the fused score
            if min_score is not None and score < min_score:
                continue

            if not self._gbif_allowed(idx, normalized_query):
                continue

            chunk = self.chunks[idx]

            document_id = chunk["document_id"]

            count = document_counts.get(document_id, 0)

            if count >= 2:
                continue

            results.append({
                **chunk,
                "score": score,
                "keyword_score": float(keyword[idx]),
                "rank_score": float(fused[idx])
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

            title = result["title"]
            if result.get("section"):
                title += f" — {result['section']}"

            context_parts.append(
                f"[Source {i}]\n"
                f"Title: {title}\n"
                f"Content: {result['text']}"
            )

            sources.append({
                "source_id": i,
                "title": title,
                "url": result.get("url"),
                "doi": result.get("doi"),
                "page": result.get("page"),
                "score": result["score"]
            })

        return "\n\n".join(context_parts), sources

"""Rebuild the RAG index in data/processed/rag/.

Run from the project root:

    python -m src.rag.build_index

Inputs
    data/processed/documents.jsonl       scientific papers (Europe PMC)
    data/processed/gbif_documents.jsonl  GBIF species occurrence summaries
    data/raw/...                         documents listed in src/rag/corpus.json
    src/rag/corpus.json                  excluded papers and raw document metadata

Outputs (the previous index is copied to data/processed/rag_previous/ first)
    biodiversity.faiss, chunks.jsonl, config.json, corpus_audit.csv

Every chunk is embedded as "passage: <title> — <section>\n<text>", the
format multilingual-e5 expects (queries use "query: ").
"""

import bisect
import csv
import hashlib
import html
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"
OUT_DIR = ROOT / "data/processed/rag"
BACKUP_DIR = ROOT / "data/processed/rag_previous"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHUNK_TOKENS = 250
OVERLAP_TOKENS = 40
PASSAGE_PREFIX = "passage: "


def clean_title(title):
    """Titles from Europe PMC carry escaped HTML such as &lt;i&gt;."""
    title = re.sub(r"<[^>]+>", "", html.unescape(title or ""))
    return title.replace("﻿", "").strip()


def clean_text(text):
    text = text.replace("﻿", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # hyphenated line breaks
    return re.sub(r"\s+", " ", text).strip()


def token_windows(text, tokenizer):
    """Split text into windows of CHUNK_TOKENS tokens with OVERLAP_TOKENS
    overlap. Returns (start_char, chunk_text) pairs cut from the original
    text, so no characters are changed by decoding."""
    offsets = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True,
        verbose=False
    )["offset_mapping"]
    if not offsets:
        return []
    windows = []
    step = CHUNK_TOKENS - OVERLAP_TOKENS
    for start in range(0, len(offsets), step):
        end = min(start + CHUNK_TOKENS, len(offsets))
        a, b = offsets[start][0], offsets[end - 1][1]
        # Snap to word boundaries: a token can start or end mid-word
        a = text.rfind(" ", 0, a) + 1
        space = text.find(" ", b)
        b = len(text) if space < 0 else space
        windows.append((a, text[a:b].strip()))
        if end == len(offsets):
            break
    return windows


def markdown_sections(text):
    """Yield (section_name, section_text) for every "## " section.

    "# " headings after the first one are group names (e.g. "MAMÍFEROS")
    and are prefixed to the section name. Text before the first "## "
    section describes the file itself and is skipped."""
    group, heading, lines = None, None, []
    first_title_seen = False

    def flush():
        body = clean_text("\n".join(lines))
        if heading and body:
            name = f"{group} › {heading}" if group else heading
            yield name, f"{heading}. {body}"

    for line in text.splitlines():
        if line.startswith("# "):
            if first_title_seen:
                yield from flush()
                group, heading, lines = line[2:].strip(), None, []
            first_title_seen = True
        elif line.startswith("## "):
            yield from flush()
            heading, lines = line[3:].strip(), []
        elif line.strip() != "---":
            lines.append(line)
    yield from flush()


def pdf_pages(path):
    from pypdf import PdfReader
    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def chunk_id(document_id, number, text):
    return hashlib.sha256(
        f"{document_id}|{number}|{text}".encode("utf-8")
    ).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_chunks(tokenizer, corpus):
    excluded = {d["document_id"] for d in corpus["excluded_documents"]}
    chunks, audit = [], []

    def add(meta, pieces, full_text):
        """pieces: list of (section, page, text)."""
        for number, (section, page, text) in enumerate(pieces):
            chunk = {**meta, "text": text, "chunk_number": number,
                     "chunk_id": chunk_id(meta["document_id"], number, text)}
            if section:
                chunk["section"] = section
            if page:
                chunk["page"] = page
            chunks.append(chunk)
        audit.append({
            "document_id": meta["document_id"],
            "title": meta["title"],
            "category": meta.get("category", ""),
            "source": meta.get("source", ""),
            "chunks": len(pieces),
            "words": len(full_text.split()),
            "costa_rica_mentions": len(re.findall(r"costa\s+rica", full_text, re.I)),
            "license": meta.get("license", ""),
            "url": meta.get("url", ""),
        })

    # 1. Scientific papers
    for doc in read_jsonl(ROOT / "data/processed/documents.jsonl"):
        if doc["document_id"] in excluded:
            continue
        meta = {k: v for k, v in doc.items() if k not in ("text", "text_hash", "word_count")}
        meta["title"] = clean_title(doc["title"])
        text = clean_text(doc["text"])
        add(meta, [(None, None, t) for _, t in token_windows(text, tokenizer)], text)

    # 2. GBIF species summaries: one short chunk each
    for doc in read_jsonl(ROOT / "data/processed/gbif_documents.jsonl"):
        meta = {k: v for k, v in doc.items() if k != "text"}
        add(meta, [(None, None, doc["text"])], doc["text"])

    # 3. Raw documents
    for spec in corpus["raw_documents"]:
        path = RAW_DIR / spec["file"]
        meta = {k: v for k, v in spec.items() if k not in ("file", "split")}
        meta["file"] = f"data/raw/{spec['file']}"
        pieces = []

        if spec.get("split") == "sections":
            full = path.read_text(encoding="utf-8")
            for section, text in markdown_sections(full):
                pieces += [(section, None, t) for _, t in token_windows(text, tokenizer)]

        elif path.suffix.lower() == ".pdf":
            pages = [clean_text(p) for p in pdf_pages(path)]
            starts, full = [], ""
            for p in pages:
                starts.append(len(full))
                full += p + " "
            for start, t in token_windows(full, tokenizer):
                page = bisect.bisect_right(starts, start)  # 1-based page
                pieces.append((None, page, t))

        else:
            full = clean_text(path.read_text(encoding="utf-8"))
            pieces = [(None, None, t) for _, t in token_windows(full, tokenizer)]

        add(meta, pieces, full)

    missing = excluded - {
        d["document_id"] for d in read_jsonl(ROOT / "data/processed/documents.jsonl")
    }
    if missing:
        print("Warning: excluded ids not found in documents.jsonl:", sorted(missing))
    return chunks, audit


def embedding_text(chunk):
    title = chunk["title"]
    if chunk.get("section"):
        title += f" — {chunk['section']}"
    return f"{PASSAGE_PREFIX}{title}\n{chunk['text']}"


def main():
    corpus = json.loads((ROOT / "src/rag/corpus.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    chunks, audit = build_chunks(model.tokenizer, corpus)
    print(f"{len(audit)} documents, {len(chunks)} chunks. Embedding...")

    start = time.perf_counter()
    vectors = model.encode(
        [embedding_text(c) for c in chunks],
        batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    ).astype("float32")
    elapsed = time.perf_counter() - start

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    # Copy the current index over the backup file by file. The folder itself
    # is never deleted: OneDrive can lock it, and a failed rmtree left the
    # backup empty (2026-12-11).
    if OUT_DIR.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        for item in OUT_DIR.iterdir():
            if item.is_file():
                shutil.copy2(item, BACKUP_DIR / item.name)
        print(f"Previous index copied to {BACKUP_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(OUT_DIR / "biodiversity.faiss"))
    with open(OUT_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "corpus_audit.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)

    by_source = lambda pred: sum(1 for a in audit if pred(a))
    config = {
        "project": "Ecosystem Sandbox",
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": int(vectors.shape[1]),
        "chunk_size": CHUNK_TOKENS,
        "chunk_overlap": OVERLAP_TOKENS,
        "passage_prefix": PASSAGE_PREFIX,
        "title_in_embedding": True,
        "documents": len(audit),
        "scientific_documents": by_source(lambda a: a["document_id"].startswith("PMC")),
        "species_documents": by_source(lambda a: a["source"] == "GBIF"),
        "raw_documents": by_source(lambda a: a["document_id"].startswith("RAW_")),
        "excluded_documents": [d["document_id"] for d in corpus["excluded_documents"]],
        "total_chunks": len(chunks),
        "indexed_vectors": int(index.ntotal),
        "index_type": "IndexFlatIP",
        "similarity": "cosine",
        "normalized_embeddings": True,
        "device": "cpu",
        "embedding_time_seconds": round(elapsed, 1),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (OUT_DIR / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

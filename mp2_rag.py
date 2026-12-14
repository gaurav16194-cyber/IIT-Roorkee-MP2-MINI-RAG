"""MP2 · Mini-RAG — Sherlock Holmes Q&A Pipeline
================================================

Complete end-to-end RAG pipeline over the Sherlock Holmes corpus:
    corpus/*.txt  ->  chunks  ->  embeddings  ->  Qdrant
                                                  |
                              question  ->  retrieve  ->  answer + citations
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters

openai = OpenAI()
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).
    """
    docs: list[dict[str, Any]] = []
    for file_path in sorted(corpus_dir.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8").strip()
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        title = lines[0] if lines else file_path.stem
        docs.append({
            "source": file_path.name,
            "title": title,
            "text": raw_text,
        })
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def _is_section_header(paragraph: str) -> bool:
    """Detect short standalone headings without terminal punctuation."""
    stripped = paragraph.strip()
    if "\n" in stripped or len(stripped) > 70:
        return False
    return not stripped.endswith((".", "!", "?", '"', "'"))


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document on paragraph boundaries while tracking section headers.

    Packs paragraphs up to TARGET_CHUNK_SIZE characters with CHUNK_OVERLAP
    between consecutive chunks in the same section.
    """
    paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]

    # Skip the first paragraph if it repeats the story title
    if paragraphs and paragraphs[0] == doc["title"]:
        paragraphs = paragraphs[1:]

    chunks: list[dict[str, Any]] = []
    current_section = "Introduction"
    current_text = ""

    for para in paragraphs:
        if _is_section_header(para):
            if current_text:
                chunks.append({
                    "source": doc["source"],
                    "title": doc["title"],
                    "section": current_section,
                    "text": current_text.strip(),
                })
                current_text = ""
            current_section = para
            continue

        if not current_text:
            current_text = para
        elif len(current_text) + 2 + len(para) <= TARGET_CHUNK_SIZE:
            current_text += "\n\n" + para
        else:
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": current_section,
                "text": current_text.strip(),
            })
            overlap = current_text[-CHUNK_OVERLAP:].strip() if CHUNK_OVERLAP > 0 else ""
            current_text = f"{overlap}\n\n{para}".strip() if overlap else para

    if current_text:
        chunks.append({
            "source": doc["source"],
            "title": doc["title"],
            "section": current_section,
            "text": current_text.strip(),
        })

    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).
    """
    if not texts:
        return []
    response = openai.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection."""
    if qdrant.collection_exists(collection_name=COLLECTION_NAME):
        qdrant.delete_collection(collection_name=COLLECTION_NAME)

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert into Qdrant."""
    if not chunks:
        return

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a query using Qdrant's query_points API."""
    query_vector = embed_texts([query])[0]

    search_result = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True,
    )

    results: list[dict[str, Any]] = []
    for point in search_result.points:
        payload = dict(point.payload or {})
        payload["score"] = round(float(point.score), 4)
        results.append(payload)

    return results


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result."""
    start_time = time.perf_counter()

    chunks = retrieve(question, k=k)

    context_blocks = [
        f"}} — {c['section']}]\n{c['text']}"
        for c in chunks
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    user_message = (
        f"Excerpts:\n{context_str}\n\n"
        f"Question: {question}"
    )

    completion = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer_text = completion.choices[0].message.content or ""
    latency_ms = round((time.perf_counter() - start_time) * 1000)

    citations = [
        {
            "source": c["source"],
            "title": c["title"],
            "section": c["section"],
            "score": c.get("score"),
        }
        for c in chunks
    ]

    return {
        "question": question,
        "answer": answer_text.strip(),
        "citations": citations,
        "latency_ms": latency_ms,
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
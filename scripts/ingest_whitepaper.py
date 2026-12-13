"""Load data/bitcoin_whitepaper.txt into the Supabase 'documents' table (content + 768-dim embedding).

Usage (from the repository root):
    python -m scripts.ingest_whitepaper --dry-run    # print the chunks, touch nothing
    python -m scripts.ingest_whitepaper              # embed the chunks and replace the table contents

Needs GEMINI_API_KEY, SUPABASE_URL and SUPABASE_KEY in the environment or in .env (never in the code).
"""
import argparse
import os
import re
import statistics
import time
from pathlib import Path

from scripts.prepare_whitepaper import HEADING

SOURCE_PATH = Path(__file__).resolve().parent.parent / "data" / "bitcoin_whitepaper.txt"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
MAX_CHUNK_CHARS = 800  # about one paragraph; longer ones are split at sentence boundaries
MIN_CHUNK_CHARS = 200  # smaller pieces are merged with a neighbour from the same section

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def build_chunks(text: str) -> list[str]:
    """One chunk per paragraph, prefixed with its section heading so the embedding keeps the context."""
    chunks = []
    for heading, paragraphs in _sections(text):
        pieces = [piece for paragraph in paragraphs for piece in _split_long(paragraph)]
        merged: list[str] = []
        for piece in pieces:
            if merged and len(merged[-1]) < MIN_CHUNK_CHARS and len(merged[-1]) + 1 + len(piece) <= MAX_CHUNK_CHARS:
                merged[-1] += f" {piece}"
            else:
                merged.append(piece)
        if len(merged) > 1 and len(merged[-1]) < MIN_CHUNK_CHARS and len(merged[-2]) + 1 + len(merged[-1]) <= MAX_CHUNK_CHARS:
            tail = merged.pop()  # pop first: "merged[-2] += merged.pop()" writes into the wrong slot
            merged[-1] += f" {tail}"
        chunks.extend(f"{heading}\n{piece}" for piece in merged)
    return chunks


def _sections(text: str):
    """Yield (heading, paragraphs) for every section of the cleaned text."""
    heading, paragraphs = "Abstract", []
    for block in (b.strip() for b in text.split("\n\n")):
        if not block:
            continue
        if HEADING.match(block):
            if paragraphs:
                yield heading, paragraphs
            heading, paragraphs = block, []
        else:
            paragraphs.append(block.removeprefix("Abstract.").strip())
    if paragraphs:
        yield heading, paragraphs


def _split_long(paragraph: str) -> list[str]:
    """Pack whole sentences into pieces of at most MAX_CHUNK_CHARS."""
    pieces, current = [], ""
    for sentence in SENTENCE_SPLIT.split(paragraph):
        if current and len(current) + 1 + len(sentence) > MAX_CHUNK_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    return [*pieces, current] if current else pieces


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the whitepaper chunks into Supabase.")
    parser.add_argument("--dry-run", action="store_true", help="print the chunks and exit")
    args = parser.parse_args()

    chunks = build_chunks(SOURCE_PATH.read_text(encoding="utf-8"))
    if not chunks:
        raise SystemExit(f"No chunks built, is {SOURCE_PATH} empty?")
    sizes = [len(chunk) for chunk in chunks]
    print(f"{len(chunks)} chunks, {min(sizes)}-{max(sizes)} chars (median {statistics.median(sizes):.0f})")
    if args.dry_run:
        for i, chunk in enumerate(chunks, 1):
            print(f"\n--- chunk {i} ({len(chunk)} chars) ---\n{chunk}")
        return

    from dotenv import load_dotenv
    from google import genai
    from google.genai import types
    from supabase import create_client

    load_dotenv()
    gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    database = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

    rows = []
    for i, chunk in enumerate(chunks, 1):
        response = gemini.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=chunk,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=EMBEDDING_DIM),
        )
        rows.append({"content": chunk, "embedding": response.embeddings[0].values})
        print(f"embedded {i}/{len(chunks)}", end="\r")
        time.sleep(0.1)

    # Replace the table only after every embedding succeeded, so a failure cannot leave it half-empty
    database.table("documents").delete().neq("id", 0).execute()
    database.table("documents").insert(rows).execute()
    print(f"\nDone: {len(rows)} chunks stored in 'documents'.")


if __name__ == "__main__":
    main()
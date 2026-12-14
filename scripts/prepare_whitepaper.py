"""Turn the Bitcoin whitepaper PDF into the clean text file that is the single source for the vector DB.

Usage (from the repository root):
    python -m scripts.prepare_whitepaper             # downloads the PDF from bitcoin.org
    python -m scripts.prepare_whitepaper my.pdf      # or reads a local copy

Review data/bitcoin_whitepaper.txt afterwards and commit it: ingestion reads this file, never the PDF.
"""
import io
import re
import sys
import unicodedata
from pathlib import Path

import requests

WHITEPAPER_URL = "https://bitcoin.org/bitcoin.pdf"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "bitcoin_whitepaper.txt"

HEADING = re.compile(r"^\d{1,2}\.\s+[A-Z][^.]{2,60}$")  # e.g. "7. Reclaiming Disk Space"
ABSTRACT = re.compile(r"^Abstract\.", re.MULTILINE)
REFERENCES = re.compile(r"^References\s*$", re.MULTILINE)
SENTENCE_END = (".", "!", "?")
MIN_LINE_CHARS = 40  # a shorter line without sentence punctuation is a figure label or a formula fragment
# Hyphens that PDF extraction loses at line breaks
EXTRACTION_FIXES = {"proofof-work": "proof-of-work", "nonreversible": "non-reversible"}


def clean_pdf_text(pages: list[str]) -> tuple[str, list[str]]:
    """Return (clean text, dropped lines). Paragraphs in the text are separated by a blank line."""
    text = unicodedata.normalize("NFKC", "\n".join(pages))
    for broken, fixed in EXTRACTION_FIXES.items():
        text = text.replace(broken, fixed)

    # Keep the body only: drop the title block before the abstract and everything from the references on
    if match := ABSTRACT.search(text):
        text = text[match.start():]
    if match := REFERENCES.search(text):
        text = text[:match.start()]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    lines, dropped = _cut_listing_and_tables(lines)
    prose = []
    for line in lines:
        (prose if _is_prose(line) else dropped).append(line)
    # PDF justification leaves runs of spaces inside sentences
    paragraphs = (" ".join(paragraph.split()) for paragraph in _paragraphs(prose))
    return "\n\n".join(paragraphs) + "\n", dropped


def _cut_listing_and_tables(lines: list[str]) -> tuple[list[str], list[str]]:
    """Cut the C listing and the result tables of section 11 (up to the conclusion's heading)."""
    start = next((i for i, line in enumerate(lines) if line.startswith("Converting to C code")), None)
    end = next((i for i, line in enumerate(lines) if HEADING.match(line) and line.startswith("12.")), None)
    if start is None or end is None or start > end:
        return lines, []
    return lines[:start] + lines[end:], lines[start:end]


def _is_prose(line: str) -> bool:
    """Headings and sentences are prose; figure labels, formula and code fragments are not."""
    if line.endswith("...") and len(line) < MIN_LINE_CHARS:
        return False  # figure labels such as "Item Item ..."
    if HEADING.match(line) or line.endswith(SENTENCE_END):
        return True
    words = line.split()
    capitalized = sum(word[0].isupper() for word in words) / len(words)
    return len(line) >= MIN_LINE_CHARS and capitalized < 0.6  # long, mostly lowercase = a wrapped sentence


def _paragraphs(lines: list[str]) -> list[str]:
    """Re-join hard-wrapped lines into paragraphs; headings stay on their own."""
    body = [line for line in lines if not HEADING.match(line)]
    full_width = sorted(map(len, body))[int(0.9 * len(body))] if body else 0
    paragraphs, current = [], []

    def flush() -> None:
        if current:
            paragraphs.append(_join(current))
            current.clear()

    for line in lines:
        if HEADING.match(line):
            flush()
            paragraphs.append(line)
            continue
        current.append(line)
        # A short last line ends a paragraph. "Short" is measured against the paragraph's own lines,
        # because the abstract is set in a narrower column than the body text.
        width = max(map(len, current[:-1]), default=full_width)
        if line.endswith(SENTENCE_END) and len(line) < 0.85 * width:
            flush()
    flush()
    return paragraphs


def _join(lines: list[str]) -> str:
    text = lines[0]
    for line in lines[1:]:
        text += line if text.endswith("-") else f" {line}"  # "proof-" + "of-work" -> "proof-of-work"
    return text


def main() -> None:
    from pypdf import PdfReader

    if len(sys.argv) > 1:
        pdf_bytes = Path(sys.argv[1]).read_bytes()
    else:
        response = requests.get(WHITEPAPER_URL, timeout=15)
        response.raise_for_status()
        pdf_bytes = response.content

    pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(pdf_bytes)).pages]
    text, dropped = clean_pdf_text(pages)
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(text, encoding="utf-8")

    print(f"Saved {OUTPUT_PATH} ({len(text)} chars, {len(text.strip().split(chr(10) * 2))} paragraphs and headings)")
    if not text.startswith("Abstract."):
        print("WARNING: the abstract was not found, the title block may still be in the file")
    if "References" in text or "Converting to C code" in text:
        print("WARNING: the references or the C listing were not cut, check the file")
    print(f"Dropped {len(dropped)} non-prose lines. Make sure none of them is real text:")
    for line in dropped:
        print("   ", repr(line))


if __name__ == "__main__":
    main()
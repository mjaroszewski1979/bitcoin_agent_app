import pytest

from scripts.ingest_whitepaper import MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, SOURCE_PATH, _sections, build_chunks
from scripts.prepare_whitepaper import clean_pdf_text

pytestmark = pytest.mark.unit

SECTIONS = [
    "1. Introduction", "2. Transactions", "3. Timestamp Server", "4. Proof-of-Work", "5. Network",
    "6. Incentive", "7. Reclaiming Disk Space", "8. Simplified Payment Verification",
    "9. Combining and Splitting Value", "10. Privacy", "11. Calculations", "12. Conclusion",
]
NOISE = ["satoshin@", "www.bitcoin.org", "Hash01", "Prev Hash Nonce", "Block Header (Block Hash)", "proofof", "nonreversible", "Item Item", "Tx Tx"]

# A miniature "PDF extraction": title block, hard-wrapped lines, figure labels, page numbers, a listing, references
RAW_PAGES = [
    "Title of a Toy Paper\nA. Author\nauthor@example.com\nwww.example.org\n"
    "Abstract. A toy system lets two parties exchange tokens without a middleman. It keeps\n"
    "a shared log that is hard to rewrite.\n"
    "1. Introduction\n"
    "The first paragraph is wrapped by the PDF in the middle of a sentence, so every line break\n"
    "falls inside the text and proofof-work is split.\n"
    "The second paragraph starts here and ends on a short line.\n"
    "1\n",
    "7. Reclaiming Disk Space\n"
    "Old entries can be discarded once enough newer entries are stacked on top of them, which\n"
    "keeps the log small.\n"
    "Block Header (Block Hash)\nPrev Hash Nonce\nItem Item ...\nHash01\nHash0 Hash1 Hash2 Hash3\n"
    "Entries Hashed in a Tree After Pruning Tx0-2 from the Block\n"
    "2\n",
    "11. Calculations\n"
    "An attacker can only try to rewrite his own recent entries, and the odds fall quickly.\n"
    "qz={\n1 if p<=q\nq/ p\nz\n"
    "Converting to C code...\n#include <math.h>\ndouble Probability(double q, int z)\n{\n return sum;\n}\n"
    "q=0.1\nz=0 P=1.0000000\n"
    "12. Conclusion\n"
    "The toy system works without trust.\n"
    "References\n[1] W. Dai, \"b-money,\" 1998.\n",
]


@pytest.fixture(scope="module")
def cleaned():
    return clean_pdf_text(RAW_PAGES)


def test_cleaning_removes_noise(cleaned):
    text, dropped = cleaned
    for token in ("author@example.com", "Hash01", "Prev Hash Nonce", "Item Item", "#include", "b-money", "Converting to C code", "References"):
        assert token not in text
    assert "Hash01" in dropped and "Prev Hash Nonce" in dropped


def test_cleaning_keeps_structure_and_joins_wrapped_lines(cleaned):
    text, _ = cleaned
    blocks = text.strip().split("\n\n")
    assert blocks[0].startswith("Abstract. A toy system lets two parties")
    assert "1. Introduction" in blocks and "12. Conclusion" in blocks
    assert all("\n" not in block for block in blocks)  # one line per paragraph or heading
    assert len(blocks) == 10  # abstract + 4 headings + 5 paragraphs
    assert "proof-of-work" in text and "proofof" not in text


def test_chunks_carry_their_section_heading():
    text = "1. Introduction\n\nFirst paragraph.\n\n2. Transactions\n\nSecond paragraph."
    assert build_chunks(text) == ["1. Introduction\nFirst paragraph.", "2. Transactions\nSecond paragraph."]


def test_long_paragraph_is_split_on_sentence_boundaries():
    paragraph = " ".join(f"Sentence number {i} talks about the toy ledger." for i in range(40))
    chunks = build_chunks(f"3. Timestamp Server\n\n{paragraph}")
    assert len(chunks) > 1
    for chunk in chunks:
        heading, body = chunk.split("\n", 1)
        assert heading == "3. Timestamp Server" and len(body) <= MAX_CHUNK_CHARS and body.endswith(".")


def test_tiny_paragraphs_are_merged_but_big_ones_are_not():
    small, big = "A short note.", "A longer paragraph. " * 40
    chunks = build_chunks(f"5. Network\n\n{small}\n\n{small}\n\n{big.strip()}")
    assert chunks[0] == f"5. Network\n{small} {small}"
    assert len(chunks) == 2


@pytest.mark.parametrize("paragraphs_before_tail", [1, 2, 3])
def test_short_tail_is_merged_without_losing_text(paragraphs_before_tail):
    paragraphs = [f"Paragraph {i} about the ledger. " * 10 for i in range(paragraphs_before_tail)]
    paragraphs = [p.strip() for p in paragraphs]
    chunks = build_chunks("\n\n".join(["5. Network", *paragraphs, "Short tail."]))
    expected = [*paragraphs[:-1], f"{paragraphs[-1]} Short tail."]
    assert chunks == [f"5. Network\n{body}" for body in expected]


def test_abstract_solution_is_not_split_from_its_explanation(chunks):
    solution = "using a peer-to-peer network. The network timestamps transactions"
    assert any(solution in chunk for chunk in chunks)


# --- the real data: skipped until data/bitcoin_whitepaper.txt has been generated and committed ---

@pytest.fixture(scope="module")
def chunks():
    if not SOURCE_PATH.exists():
        pytest.skip("data/bitcoin_whitepaper.txt is missing, run: python -m scripts.prepare_whitepaper")
    return build_chunks(SOURCE_PATH.read_text(encoding="utf-8"))


def test_real_chunks_contain_no_noise(chunks):
    noisy = {token: [c[:60] for c in chunks if token in c] for token in NOISE}
    assert not any(noisy.values()), noisy


def test_real_chunks_have_sane_size(chunks):
    assert 15 <= len(chunks) <= 120
    for chunk in chunks:
        assert len(chunk.split("\n", 1)[1]) <= MAX_CHUNK_CHARS, chunk[:80]
    assert sum(len(c) < MIN_CHUNK_CHARS for c in chunks) <= len(chunks) // 4  # only a few leftovers are allowed


def test_real_chunks_start_and_end_on_sentence_boundaries(chunks):
    for chunk in chunks:
        body = chunk.split("\n", 1)[1]
        assert body[0].isupper() or body[0].isdigit(), f"starts mid-sentence: {body[:60]!r}"
        assert body.endswith((".", "!", "?", ":")), f"ends mid-sentence: {body[-60:]!r}"


def test_real_chunks_lose_and_duplicate_nothing(chunks):
    text = SOURCE_PATH.read_text(encoding="utf-8")
    source = " ".join(p for _, paragraphs in _sections(text) for p in paragraphs)
    stored = " ".join(chunk.split("\n", 1)[1] for chunk in chunks)
    assert stored.split() == source.split()


@pytest.mark.parametrize("section", SECTIONS)
def test_real_chunks_cover_every_section(chunks, section):
    assert any(chunk.startswith(f"{section}\n") for chunk in chunks)
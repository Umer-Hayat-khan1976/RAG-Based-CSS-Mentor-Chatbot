from core.document_processor import clean_text
from core.text_splitter import resolve_chunk_settings, split_documents
from loaders.base import LoadedDocument


def make_doc(n_sentences=60):
    text = " ".join(f"Sentence number {i} talks about the CSS examination." for i in range(n_sentences))
    return LoadedDocument(text, "notes.txt", "TXT", section_reference="Lines 1-9")


def test_chunk_size_respected():
    chunks = list(split_documents([make_doc()], 800, 120))
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)


def test_chunk_size_is_clamped_to_500_1000():
    assert resolve_chunk_settings(5000, 120)[0] == 1000
    assert resolve_chunk_settings(100, 120)[0] == 500


def test_overlap_between_consecutive_chunks():
    chunks = list(split_documents([make_doc()], 800, 120))
    for left, right in zip(chunks, chunks[1:]):
        tail = left.text[-60:]
        assert tail in right.text or right.text[:60] in left.text


def test_metadata_retained_and_chunk_index_unique():
    chunks = list(split_documents([make_doc()], 800, 120))
    assert all(c.metadata["source"] == "notes.txt" and c.metadata["section_reference"] == "Lines 1-9" for c in chunks)
    indexes = [c.metadata["chunk_index"] for c in chunks]
    assert indexes == list(range(len(chunks)))


def test_clean_text_normalizes_whitespace_and_hyphen_breaks():
    assert clean_text("exami-\nnation   rules\r\n\r\n\r\n\r\nnext") == "examination rules\n\nnext"

from core.ingestion_manager import IngestionManager, IngestionRegistry
from core.vector_store import VectorStore
from utils.metadata_utils import make_doc_id


def test_insertion_and_counts(manager, sample_bytes):
    result = manager.ingest_bytes("sample_css_rules.pdf", sample_bytes["sample_css_rules.pdf"])
    assert result.status == "indexed" and result.chunks > 0
    assert manager.total_chunks() == result.chunks
    entry = manager.list_documents()[0]
    assert entry["status"] == "Indexed" and entry["file_type"] == "PDF" and entry["chunks"] == result.chunks


def test_persistence_across_restart(tmp_path, embedder, sample_bytes):
    path, reg = tmp_path / "db", tmp_path / "reg.json"
    first = IngestionManager(VectorStore(path, "persist_test"), embedder, IngestionRegistry(reg))
    count = first.ingest_bytes("sample_subjects.csv", sample_bytes["sample_subjects.csv"]).chunks
    second = IngestionManager(VectorStore(path, "persist_test"), embedder, IngestionRegistry(reg))  # "restart"
    assert second.total_chunks() == count
    assert second.list_documents()[0]["filename"] == "sample_subjects.csv"


def test_duplicate_upload_creates_no_new_chunks(manager, sample_bytes):
    data = sample_bytes["sample_study_notes.txt"]
    manager.ingest_bytes("sample_study_notes.txt", data)
    before = manager.total_chunks()
    again = manager.ingest_bytes("sample_study_notes.txt", data)
    assert again.status == "duplicate" and manager.total_chunks() == before


def test_same_content_under_new_name_is_duplicate(manager, sample_bytes):
    data = sample_bytes["sample_study_notes.txt"]
    manager.ingest_bytes("a.txt", data)
    result = manager.ingest_bytes("b.txt", data)
    assert result.status == "duplicate" and len(manager.list_documents()) == 1


def test_updated_file_replaces_old_chunks_only(manager, store, sample_bytes):
    manager.ingest_bytes("other.txt", b"Completely unrelated gardening notes about roses and tulips.")
    manager.ingest_bytes("notes.txt", b"Old version talks about the Lahore Resolution.")
    other_id, notes_id = make_doc_id("other.txt"), make_doc_id("notes.txt")
    other_before = store.count_for_doc(other_id)
    result = manager.ingest_bytes("notes.txt", b"New version talks about the Objectives Resolution of 1949.")
    assert result.status == "updated"
    assert store.count_for_doc(notes_id) == result.chunks
    assert store.count_for_doc(other_id) == other_before
    texts = store._collection.get(where={"doc_id": notes_id})["documents"]
    assert all("Old version" not in t for t in texts) and any("New version" in t for t in texts)


def test_delete_removes_only_one_document(manager, store, sample_bytes):
    manager.ingest_bytes("sample_css_rules.pdf", sample_bytes["sample_css_rules.pdf"])
    manager.ingest_bytes("sample_subjects.csv", sample_bytes["sample_subjects.csv"])
    csv_chunks = store.count_for_doc(make_doc_id("sample_subjects.csv"))
    assert manager.delete_document(make_doc_id("sample_css_rules.pdf")) is True
    assert store.count_for_doc(make_doc_id("sample_css_rules.pdf")) == 0
    assert store.count() == csv_chunks
    assert [d["filename"] for d in manager.list_documents()] == ["sample_subjects.csv"]
    assert manager.delete_document("missing") is False


def test_failed_file_is_recorded_and_leaves_no_chunks(manager):
    result = manager.ingest_bytes("broken.pdf", b"not a pdf")
    assert result.status == "failed" and manager.total_chunks() == 0
    assert manager.list_documents()[0]["status"] == "Failed"


def test_failed_update_keeps_old_version(manager, sample_bytes):
    manager.ingest_bytes("doc.pdf", sample_bytes["sample_css_rules.pdf"])
    count = manager.total_chunks()
    result = manager.ingest_bytes("doc.pdf", b"corrupted now")
    assert result.status == "failed" and "kept" in result.message
    assert manager.total_chunks() == count
    assert manager.list_documents()[0]["status"] == "Indexed"


def test_partial_ingestion_failure_is_rolled_back(store, registry, embedder):
    class Flaky:
        calls = 0

        def embed_documents(self, texts):
            Flaky.calls += 1
            if Flaky.calls == 2:
                raise RuntimeError("boom")
            return embedder.embed_documents(texts)

        def embed_query(self, text):
            return embedder.embed_query(text)

    mgr = IngestionManager(store, Flaky(), registry, batch_size=2)
    big = ("Pakistan Affairs sentence about the constitution. " * 200).encode()
    result = mgr.ingest_bytes("big.txt", big)
    assert result.status == "failed"
    assert store.count() == 0  # first batch was rolled back


def test_unsupported_format(manager):
    assert manager.ingest_bytes("virus.exe", b"x").status == "failed"

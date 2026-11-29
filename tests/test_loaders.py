import pandas as pd
import pytest

from conftest import SAMPLES
from loaders import EmptyDocumentError, LoaderError, UnsupportedFileTypeError, load_documents


def test_pdf_extraction_and_page_metadata():
    docs = list(load_documents(SAMPLES / "sample_css_rules.pdf"))
    assert len(docs) == 2
    assert [d.page_number for d in docs] == [1, 2]
    assert all(d.source == "sample_css_rules.pdf" and d.file_type == "PDF" for d in docs)
    assert "Pakistan Affairs" in docs[1].page_content
    assert docs[1].location == "Page 2"


def test_corrupted_pdf_raises_friendly_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(LoaderError):
        list(load_documents(bad))


def test_scanned_pdf_is_not_silently_accepted(tmp_path):
    import pymupdf

    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(page.rect, pixmap=pix)
    doc.save(path)
    with pytest.raises(EmptyDocumentError) as err:
        list(load_documents(path))
    assert "scanned" in str(err.value).lower()


def test_docx_extracts_paragraphs_tables_and_sections():
    docs = list(load_documents(SAMPLES / "sample_pms_guidelines.docx"))
    assert all(d.file_type == "DOCX" for d in docs)
    refs = [d.section_reference for d in docs]
    assert any("Provincial Commissions" in r for r in refs)
    commissions = next(d for d in docs if "Provincial Commissions" in d.section_reference)
    assert "Punjab | Punjab Public Service Commission (PPSC)" in commissions.page_content  # table kept readable


def test_empty_docx_raises(tmp_path):
    from docx import Document

    path = tmp_path / "empty.docx"
    Document().save(path)
    with pytest.raises(EmptyDocumentError):
        list(load_documents(path))


def test_txt_extraction_with_line_references():
    docs = list(load_documents(SAMPLES / "sample_study_notes.txt"))
    assert docs and docs[0].file_type == "TXT"
    assert docs[0].section_reference.startswith("Lines 1-")
    assert "Lahore Resolution" in "".join(d.page_content for d in docs)


def test_txt_encoding_fallback(tmp_path):
    path = tmp_path / "latin.txt"
    path.write_bytes("Caf\xe9 notes on Pakistan".encode("cp1252"))
    docs = list(load_documents(path))
    assert "Café" in docs[0].page_content


def test_markdown_sections(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Intro\nHello world\n\n## Exam\nCSS has written papers.\n", encoding="utf-8")
    docs = list(load_documents(path))
    assert [d.file_type for d in docs] == ["MD", "MD"]
    assert docs[1].section_reference.startswith("Exam (Lines")


def test_empty_txt_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        list(load_documents(path))


def test_csv_rows_have_column_names_and_row_numbers():
    docs = list(load_documents(SAMPLES / "sample_subjects.csv"))
    assert len(docs) == 10
    assert docs[0].row_number == 1 and docs[0].location == "Row 1"
    assert "subject_name: English Essay" in docs[0].page_content
    assert "marks: 100" in docs[0].page_content


def test_csv_missing_values_are_skipped_not_printed_as_nan():
    docs = list(load_documents(SAMPLES / "sample_subjects.csv"))
    optional = next(d for d in docs if "Economics" in d.page_content)
    assert "marks:" not in optional.page_content and "nan" not in optional.page_content.lower()


def test_large_csv_streams(tmp_path):
    path = tmp_path / "big.csv"
    pd.DataFrame({"a": range(5000), "b": ["x"] * 5000}).to_csv(path, index=False)
    docs = load_documents(path)
    first = next(docs)
    assert first.row_number == 1
    assert sum(1 for _ in docs) == 4999


def test_invalid_csv(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(LoaderError):
        list(load_documents(path))


def test_unsupported_type(tmp_path):
    with pytest.raises(UnsupportedFileTypeError):
        load_documents(tmp_path / "x.exe")


def test_metadata_schema_is_consistent_across_loaders():
    keys = None
    for name in ["sample_css_rules.pdf", "sample_pms_guidelines.docx", "sample_study_notes.txt", "sample_subjects.csv"]:
        meta = next(load_documents(SAMPLES / name)).metadata()
        keys = keys or set(meta)
        assert set(meta) == keys

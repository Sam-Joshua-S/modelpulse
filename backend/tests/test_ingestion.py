"""Tests for the modular any-file ingestion registry."""

from __future__ import annotations

import io
import json
import zipfile

import docx
import pandas as pd
import pytest
from pypdf import PdfWriter

from modelpulse.ingestion import UnsupportedFormatError, registry


def _make_minimal_pdf_bytes(text: str) -> bytes:
    """Create a valid single-page PDF containing readable text without extra deps."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=200)
    # Build a minimal content stream with Helvetica font
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    resources = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
    page[NameObject("/Resources")] = resources

    escaped = text.replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({escaped}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_csv_and_tsv() -> None:
    csv_bytes = b"text,label\nInvoice wrong,billing\nApp crashes,bug\n"
    df, fmt = registry.parse(csv_bytes, "tickets.csv")
    assert fmt == "csv"
    assert len(df) == 2
    assert list(df.columns) == ["text", "label"]

    tsv_bytes = b"text\tlabel\nNeed refund\tbilling\nLogin broken\taccess\n"
    df_tsv, fmt_tsv = registry.parse(tsv_bytes, "tickets.tsv")
    assert fmt_tsv == "tsv"
    assert len(df_tsv) == 2


def test_xlsx() -> None:
    src = pd.DataFrame([{"text": "Double charged", "label": "billing"}, {"text": "Crash", "label": "bug"}])
    buf = io.BytesIO()
    src.to_excel(buf, index=False, engine="openpyxl")
    df, fmt = registry.parse(buf.getvalue(), "export.xlsx")
    assert fmt == "xlsx"
    assert len(df) == 2
    assert set(df.columns) == {"text", "label"}


def test_json_and_jsonl() -> None:
    payload = json.dumps({"records": [{"text": "a", "label": "x"}, {"text": "b", "label": "y"}]}).encode()
    df, fmt = registry.parse(payload, "data.json")
    assert fmt == "json"
    assert len(df) == 2

    jsonl = b'{"text": "hello", "label": "greet"}\n{"text": "bye", "label": "farewell"}\n'
    df_l, fmt_l = registry.parse(jsonl, "data.jsonl")
    assert fmt_l == "jsonl"
    assert len(df_l) == 2


def test_txt_and_md() -> None:
    txt = b"billing: Need receipt for Q3\nbug: Export button throws 500 error\n"
    df, fmt = registry.parse(txt, "notes.txt")
    assert fmt == "txt"
    assert set(df.columns) >= {"label", "text"}
    assert len(df) == 2

    md = b"First paragraph about refunds.\n\nSecond paragraph about SSO."
    df_md, fmt_md = registry.parse(md, "docs.md")
    assert fmt_md == "md"
    assert len(df_md) == 2


def test_pdf() -> None:
    pdf_bytes = _make_minimal_pdf_bytes("Invoice 402 double charged customer")
    df, fmt = registry.parse(pdf_bytes, "invoice.pdf")
    assert fmt == "pdf"
    assert len(df) == 1
    assert "Invoice 402" in df.iloc[0]["text"]


def test_docx() -> None:
    doc = docx.Document()
    doc.add_paragraph("Customer requested annual billing invoice.")
    doc.add_paragraph("Dashboard freezes in Safari dark mode.")
    buf = io.BytesIO()
    doc.save(buf)

    df, fmt = registry.parse(buf.getvalue(), "notes.docx")
    assert fmt == "docx"
    assert len(df) == 2


def test_labeled_zip() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("refunds/r1.txt", "Please refund invoice 99")
        zf.writestr("refunds/r2.txt", "Double charge on Visa")
        zf.writestr("bugs/b1.txt", "500 error on CSV export")
    df, fmt = registry.parse(buf.getvalue(), "corpus.zip")
    assert fmt == "zip"
    assert len(df) == 3
    assert set(df["label"]) == {"refunds", "bugs"}
    assert "source_file" in df.columns


def test_unsupported_format() -> None:
    with pytest.raises(UnsupportedFormatError):
        registry.parse(b"raw", "archive.xyz")

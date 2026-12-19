"""Modular Any-File Ingestion Engine: tables, docs, OpenAI Chat-JSONL, images/OCR & ZIP."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import docx
import pandas as pd
import pytesseract
from PIL import Image
from pypdf import PdfReader

ParserFn = Callable[[bytes, str], pd.DataFrame]


class UnsupportedFormatError(ValueError):
    """Raised when a file extension has no registered parser."""


class ParserRegistry:
    """Extensible registry mapping file extensions to DataFrame parsers."""

    def __init__(self) -> None:
        self._parsers: dict[str, ParserFn] = {}

    def register(self, *extensions: str) -> Callable[[ParserFn], ParserFn]:
        def decorator(fn: ParserFn) -> ParserFn:
            for ext in extensions:
                self._parsers[ext.lower().lstrip(".")] = fn
            return fn

        return decorator

    def supported_formats(self) -> list[str]:
        return sorted(self._parsers.keys())

    def parse(self, raw_bytes: bytes, filename: str) -> tuple[pd.DataFrame, str]:
        ext = Path(filename).suffix.lower().lstrip(".")
        if not ext or ext not in self._parsers:
            supported = ", ".join(f".{e}" for e in self.supported_formats())
            raise UnsupportedFormatError(
                f"Unsupported file format '.{ext}'. Supported formats: {supported}"
            )
        df = self._parsers[ext](raw_bytes, filename)
        if df.empty:
            raise ValueError(f"No usable rows could be extracted from '{filename}'.")
        df.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(df.columns)]
        return df, ext


registry = ParserRegistry()


def _flatten_openai_chat_records(records: list[dict[str, Any]]) -> pd.DataFrame | None:
    """Auto-detect OpenAI fine-tuning Chat-JSONL ({messages: [...]}) and flatten it."""
    if not records:
        return None
    chat_hits = sum(
        1
        for r in records[:20]
        if isinstance(r, dict) and isinstance(r.get("messages"), list)
    )
    if chat_hits < max(1, int(min(len(records), 20) * 0.7)):
        return None

    flattened: list[dict[str, str]] = []
    for rec in records:
        msgs = rec.get("messages")
        if not isinstance(msgs, list):
            continue
        sys_parts: list[str] = []
        user_parts: list[str] = []
        asst_parts: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower()
            content = str(m.get("content", "")).strip()
            if role == "system":
                sys_parts.append(content)
            elif role == "user":
                user_parts.append(content)
            elif role == "assistant":
                asst_parts.append(content)
        row: dict[str, str] = {
            "prompt": "\n".join(user_parts).strip(),
            "target": asst_parts[-1] if asst_parts else "",
        }
        if sys_parts:
            row["system_prompt"] = "\n".join(sys_parts).strip()
        if row["prompt"]:
            flattened.append(row)

    return pd.DataFrame(flattened) if flattened else None


def _ocr_image_bytes(raw_bytes: bytes, filename: str) -> tuple[str, str]:
    """Extract text from an image via pytesseract when tesseract is installed; graceful fallback."""
    img = Image.open(io.BytesIO(raw_bytes))
    width, height = img.size
    fmt = img.format or Path(filename).suffix.lstrip(".").upper()
    if shutil.which("tesseract"):
        try:
            extracted = pytesseract.image_to_string(img).strip()
            if extracted:
                return extracted, "ocr_ok"
        except Exception:
            pass
    fallback = (
        f"[Image: {filename} ({width}x{height} {fmt}) — "
        "install tesseract-ocr to enable automatic OCR text extraction]"
    )
    return fallback, "tesseract_not_installed"


def _ocr_pdf_page(raw_bytes: bytes, page_num: int) -> str:
    """Fallback OCR for scanned PDF pages when both pdftoppm and tesseract are available."""
    if not (shutil.which("pdftoppm") and shutil.which("tesseract")):
        return ""
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "doc.pdf"
        pdf_path.write_bytes(raw_bytes)
        out_prefix = Path(tmp) / "page"
        try:
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-f",
                    str(page_num),
                    "-l",
                    str(page_num),
                    str(pdf_path),
                    str(out_prefix),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            pngs = sorted(Path(tmp).glob("page*.png"))
            if pngs:
                return pytesseract.image_to_string(Image.open(pngs[0])).strip()
        except Exception:
            return ""
    return ""


def _extract_plain_text(raw_bytes: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext in ("txt", "md"):
        return raw_bytes.decode("utf-8", errors="replace").strip()
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            t = (page.extract_text() or "").strip()
            if not t:
                t = _ocr_pdf_page(raw_bytes, idx)
            if t:
                pages.append(t)
        return "\n\n".join(pages)
    if ext == "docx":
        document = docx.Document(io.BytesIO(raw_bytes))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    if ext in ("png", "jpg", "jpeg", "webp"):
        text, _ = _ocr_image_bytes(raw_bytes, filename)
        return text
    if ext in ("json", "jsonl", "csv", "tsv"):
        return raw_bytes.decode("utf-8", errors="replace").strip()
    return ""


@registry.register("csv")
def parse_csv(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw_bytes))


@registry.register("tsv")
def parse_tsv(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw_bytes), sep="\t")


@registry.register("xlsx", "xls")
def parse_excel(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")


@registry.register("json")
def parse_json(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    data: Any = json.loads(text)
    if isinstance(data, list):
        chat_df = _flatten_openai_chat_records(data)
        return chat_df if chat_df is not None else pd.DataFrame(data)
    if isinstance(data, dict):
        for key in ("data", "records", "rows", "items", "examples"):
            if key in data and isinstance(data[key], list):
                chat_df = _flatten_openai_chat_records(data[key])
                return chat_df if chat_df is not None else pd.DataFrame(data[key])
        return pd.DataFrame([data])
    raise ValueError("JSON root must be an array of objects or an object.")


@registry.register("jsonl")
def parse_jsonl(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    text = raw_bytes.decode("utf-8", errors="replace")
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    chat_df = _flatten_openai_chat_records(records)
    return chat_df if chat_df is not None else pd.DataFrame(records)


@registry.register("parquet")
def parse_parquet(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(io.BytesIO(raw_bytes))
    except ImportError as exc:
        raise ValueError(
            "Parquet support requires optional dependency 'pyarrow'."
        ) from exc


def _lines_to_dataframe(text: str, source_name: str) -> pd.DataFrame:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame()

    tab_pairs = [ln.split("\t", 1) for ln in lines if "\t" in ln]
    if len(tab_pairs) >= max(2, int(len(lines) * 0.7)):
        return pd.DataFrame(
            [
                {"label": a.strip(), "text": b.strip(), "source_file": source_name}
                for a, b in tab_pairs
            ]
        )

    colon_pairs: list[tuple[str, str]] = []
    for ln in lines:
        if ":" in ln:
            left, right = ln.split(":", 1)
            if 1 <= len(left.strip()) <= 32 and len(right.strip()) >= 5:
                colon_pairs.append((left.strip(), right.strip()))
    if len(colon_pairs) >= max(2, int(len(lines) * 0.7)):
        return pd.DataFrame(
            [
                {"label": a, "text": b, "source_file": source_name}
                for a, b in colon_pairs
            ]
        )

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = paragraphs if len(paragraphs) >= 2 else lines
    return pd.DataFrame(
        [{"text": chunk, "source_file": source_name} for chunk in chunks]
    )


@registry.register("txt", "md")
def parse_text(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    return _lines_to_dataframe(text, filename)


@registry.register("pdf")
def parse_pdf(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    reader = PdfReader(io.BytesIO(raw_bytes))
    rows: list[dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            ocr_text = _ocr_pdf_page(raw_bytes, page_num)
            text = (
                ocr_text
                if ocr_text
                else f"[Scanned PDF page {page_num} — install tesseract-ocr for automatic OCR]"
            )
        rows.append({"text": text, "page": page_num, "source_file": filename})
    return pd.DataFrame(rows)


@registry.register("docx")
def parse_docx(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    document = docx.Document(io.BytesIO(raw_bytes))
    rows: list[dict[str, Any]] = []
    if document.tables:
        first_table = document.tables[0]
        table_rows = [[c.text.strip() for c in r.cells] for r in first_table.rows]
        if len(table_rows) >= 2 and len(table_rows[0]) >= 2:
            headers = [h or f"col_{i}" for i, h in enumerate(table_rows[0])]
            return pd.DataFrame(table_rows[1:], columns=headers)

    for p in document.paragraphs:
        text = p.text.strip()
        if text:
            rows.append({"text": text, "source_file": filename})
    return pd.DataFrame(rows)


@registry.register("png", "jpg", "jpeg", "webp")
def parse_image(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    text, ocr_status = _ocr_image_bytes(raw_bytes, filename)
    return pd.DataFrame(
        [{"text": text, "ocr_status": ocr_status, "source_file": filename}]
    )


@registry.register("zip")
def parse_zip(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Extract labeled folder archives (refunds/doc1.pdf) or flat unlabeled document archives."""
    rows: list[dict[str, Any]] = []
    supported_inner = {
        "txt",
        "md",
        "pdf",
        "docx",
        "csv",
        "tsv",
        "json",
        "jsonl",
        "png",
        "jpg",
        "jpeg",
        "webp",
    }
    has_subfolders = False

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = [p for p in Path(info.filename).parts if p not in ("", ".", "__MACOSX")]
            if not parts or any(p.startswith(".") for p in parts):
                continue
            inner_name = parts[-1]
            ext = Path(inner_name).suffix.lower().lstrip(".")
            if ext not in supported_inner:
                continue

            file_bytes = zf.read(info.filename)
            text = _extract_plain_text(file_bytes, inner_name)
            if not text:
                continue
            if len(parts) >= 2:
                has_subfolders = True
                rows.append({"text": text, "label": parts[-2], "source_file": info.filename})
            else:
                rows.append({"text": text, "source_file": info.filename})

    df = pd.DataFrame(rows)
    if not has_subfolders and "label" in df.columns:
        df = df.drop(columns=["label"])
    return df


def extract_inference_inputs(
    raw_bytes: bytes, filename: str, feature_columns: list[str]
) -> list[dict[str, Any]]:
    df, _ = registry.parse(raw_bytes, filename)
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        row_dict = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        if len(feature_columns) == 1 and feature_columns[0] not in row_dict:
            text_val = row_dict.get("text") or row_dict.get("prompt") or next(
                (str(v) for v in row_dict.values() if v is not None), ""
            )
            records.append({feature_columns[0]: text_val})
        else:
            records.append(row_dict)
    return records

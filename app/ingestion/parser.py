"""
Document parsing layer.

Responsibility: turn heterogeneous enterprise file formats (pdf, docx, txt, md)
into plain text. This is intentionally isolated from chunking/embedding so a
new file format can be supported by adding one function here only
(see Q46: "analyze new data without changing source code").
"""
from pathlib import Path
from pypdf import PdfReader
from docx import Document as DocxDocument


class UnsupportedFileType(Exception):
    pass


def parse_file(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(path)
    if ext == ".docx":
        return _parse_docx(path)
    if ext in (".txt", ".md"):
        return _parse_text(path)
    raise UnsupportedFileType(f"Unsupported file type: {ext}")


def _parse_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _parse_docx(path: str) -> str:
    doc = DocxDocument(path)
    return "\n".join(p.text for p in doc.paragraphs)


def _parse_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")

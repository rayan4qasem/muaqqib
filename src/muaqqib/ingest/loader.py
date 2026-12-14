"""Load a document from disk or bytes and decide how it must be read.

The file type is decided from the content's magic bytes, not the file name, because
scans arrive with whatever extension the scanner or the sender chose. Text files are
decoded as UTF-8 (with or without a BOM) or, failing that, Windows-1256, the legacy
Arabic code page still common in government exports.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

MAX_BYTES: Final = 32 * 1024 * 1024
"""The Claude API request limit; anything larger cannot be sent in one call."""


class SourceKind(StrEnum):
    """How a document's text has to be obtained."""

    TEXT = "text"
    PDF = "pdf"
    IMAGE = "image"


class UnsupportedDocumentError(ValueError):
    """The input is empty, too large, or not a format Mu'aqqib can read."""


_IMAGE_SIGNATURES: Final = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """Raw document bytes plus what is known about them before any OCR."""

    name: str
    kind: SourceKind
    media_type: str
    data: bytes
    sha256: str
    text: str | None = None
    """The decoded text, for text inputs only."""

    @property
    def needs_ocr(self) -> bool:
        """True when the text must come from an OCR engine."""
        return self.kind is not SourceKind.TEXT


def sniff(data: bytes) -> tuple[SourceKind, str]:
    """Return the kind and media type of ``data`` from its leading bytes.

    Example:
        >>> sniff(b"%PDF-1.7 ...")
        (<SourceKind.PDF: 'pdf'>, 'application/pdf')
        >>> sniff("الموضوع: طلب".encode())
        (<SourceKind.TEXT: 'text'>, 'text/plain')
    """
    if data.startswith(b"%PDF-"):
        return SourceKind.PDF, "application/pdf"
    for signature, media_type in _IMAGE_SIGNATURES:
        if data.startswith(signature):
            return SourceKind.IMAGE, media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return SourceKind.IMAGE, "image/webp"
    return SourceKind.TEXT, "text/plain"


def decode_text(data: bytes) -> str:
    """Decode text bytes as UTF-8, falling back to Windows-1256.

    Raises:
        UnsupportedDocumentError: If the bytes are binary rather than text.
    """
    if b"\x00" in data:
        msg = "binary content that is neither PDF nor a supported image"
        raise UnsupportedDocumentError(msg)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    return data.decode("cp1256")  # defines all 256 byte values, so it cannot fail


def load_bytes(data: bytes, name: str) -> LoadedDocument:
    """Classify raw bytes into a :class:`LoadedDocument`.

    Raises:
        UnsupportedDocumentError: If the input is empty, too large, or unreadable.
    """
    if not data:
        msg = f"{name}: empty document"
        raise UnsupportedDocumentError(msg)
    if len(data) > MAX_BYTES:
        msg = f"{name}: {len(data)} bytes exceeds the {MAX_BYTES} byte limit"
        raise UnsupportedDocumentError(msg)
    kind, media_type = sniff(data)
    text = decode_text(data) if kind is SourceKind.TEXT else None
    if text is not None and not text.strip():
        msg = f"{name}: document contains only whitespace"
        raise UnsupportedDocumentError(msg)
    digest = hashlib.sha256(data).hexdigest()
    return LoadedDocument(name, kind, media_type, data, digest, text)


def load_document(path: Path) -> LoadedDocument:
    """Read a PDF, image or text file from disk.

    Raises:
        UnsupportedDocumentError: If the file is empty, too large, or unreadable.
        FileNotFoundError: If ``path`` does not exist.
    """
    size = path.stat().st_size
    if size > MAX_BYTES:
        msg = f"{path.name}: {size} bytes exceeds the {MAX_BYTES} byte limit"
        raise UnsupportedDocumentError(msg)
    return load_bytes(path.read_bytes(), path.name)

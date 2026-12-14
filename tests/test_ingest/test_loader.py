from pathlib import Path

import pytest

from muaqqib.ingest import loader
from muaqqib.ingest.loader import (
    SourceKind,
    UnsupportedDocumentError,
    decode_text,
    load_bytes,
    load_document,
    sniff,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "


@pytest.mark.parametrize(
    ("data", "kind", "media_type"),
    [
        (b"%PDF-1.7\n", SourceKind.PDF, "application/pdf"),
        (PNG, SourceKind.IMAGE, "image/png"),
        (JPEG, SourceKind.IMAGE, "image/jpeg"),
        (b"GIF89a....", SourceKind.IMAGE, "image/gif"),
        (WEBP, SourceKind.IMAGE, "image/webp"),
        ("الموضوع: طلب تجديد".encode(), SourceKind.TEXT, "text/plain"),
    ],
)
def test_sniff_uses_content_not_name(data: bytes, kind: SourceKind, media_type: str) -> None:
    assert sniff(data) == (kind, media_type)


def test_decodes_utf8_with_bom() -> None:
    assert decode_text("﻿الرقم: ١٢٣".encode()) == "الرقم: ١٢٣"


def test_falls_back_to_windows_1256() -> None:
    text = "إشارة إلى خطابكم رقم ١٢"
    legacy = "إشارة إلى خطابكم رقم 12".encode("cp1256")
    assert decode_text(legacy) == "إشارة إلى خطابكم رقم 12"
    assert text  # the Arabic-Indic form cannot be encoded in cp1256 at all


def test_rejects_binary_garbage() -> None:
    with pytest.raises(UnsupportedDocumentError, match="binary"):
        decode_text(b"\x00\x01\x02")


def test_load_text_document() -> None:
    doc = load_bytes("الموضوع: إشعار".encode(), "letter.txt")
    assert doc.kind is SourceKind.TEXT
    assert doc.text == "الموضوع: إشعار"
    assert not doc.needs_ocr
    assert len(doc.sha256) == 64


def test_image_needs_ocr() -> None:
    doc = load_bytes(PNG, "scan.pdf")  # misleading extension
    assert doc.kind is SourceKind.IMAGE
    assert doc.needs_ocr
    assert doc.text is None


@pytest.mark.parametrize("data", [b"", b"   \n\t "])
def test_rejects_empty_documents(data: bytes) -> None:
    with pytest.raises(UnsupportedDocumentError):
        load_bytes(data, "empty.txt")


def test_rejects_oversized(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(loader, "MAX_BYTES", 8)
    with pytest.raises(UnsupportedDocumentError, match="exceeds"):
        load_bytes(b"0123456789", "big.txt")
    path = tmp_path / "big.txt"
    path.write_bytes(b"0123456789")
    with pytest.raises(UnsupportedDocumentError, match="exceeds"):
        load_document(path)


def test_load_document_from_disk(tmp_path: Path) -> None:
    path = tmp_path / "letter.txt"
    path.write_text("التاريخ: ١٤٤٧/٠٦/١٥هـ", encoding="utf-8")
    doc = load_document(path)
    assert doc.name == "letter.txt"
    assert doc.text == "التاريخ: ١٤٤٧/٠٦/١٥هـ"

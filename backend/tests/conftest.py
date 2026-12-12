import io
import time
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app import db, main
from app.agents import routing
from app.core.config import settings
from app.services import vectors


def pdf_bytes(*texts: str) -> bytes:
    """Create small, valid PDFs with a text stream on each requested page."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in texts:
        page = writer.add_blank_page(600, 800)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.fixture
def qa_classifier(monkeypatch):
    classifier = AsyncMock(return_value=routing.Classification(intent="document_qa"))
    monkeypatch.setattr(routing, "classify_intent", classifier)
    return classifier


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False}
    )
    event.listen(engine, "connect", db.configure_sqlite)
    monkeypatch.setattr(db, "Session", sessionmaker(engine, expire_on_commit=False))
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(settings(), "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings(), "chroma_db_path", tmp_path / "chroma")
    monkeypatch.setattr(settings(), "max_upload_mb", 1)

    # Deterministic embeddings allow real Chroma tests without downloading model weights.
    def embed(texts):
        return [
            [float("maple" in t.lower()), float("ocean" in t.lower()), 0.1]
            for t in texts
        ]

    monkeypatch.setattr(vectors, "embed", embed)
    vectors.collection.cache_clear()
    with TestClient(main.app) as test_client:
        yield test_client
    vectors.collection.cache_clear()
    engine.dispose()


def upload(client, name, data):
    return client.post(
        "/api/documents", files={"file": (name, data, "application/pdf")}
    )


def settled(client, identity):
    for _ in range(350):
        doc = client.get(f"/api/documents/{identity}").json()
        if doc["status"] in ("Ready", "Failed"):
            return doc
        time.sleep(0.1)
    pytest.fail("Ingestion did not finish")

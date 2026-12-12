import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.config import settings
from app.core.errors import Problem
from app.db import transaction, uid
from app.models import Document
from app.rag.ingestion import UnreadablePDF, extract_pages, make_chunks
from app.schemas import DocumentView
from app.services import vectors

index_lock = RLock()


def ready_selection(requested: list[str] | None) -> list[str]:
    """None selects the ready library. An empty or stale selection has no usable scope."""
    if requested == []:
        return []
    query = select(Document.id).where(Document.status == "Ready", Document.deleting.is_(False))
    if requested is not None:
        query = query.where(Document.id.in_(requested))
    with transaction() as session:
        ready = list(session.scalars(query))
    if requested is None:
        return ready
    # Keep order and duplicates for route validation. Never silently answer from a partial selection.
    return requested if set(requested) == set(ready) else []


def path_for(document_id: str) -> Path:
    # Only server-generated IDs from database rows reach the filesystem.
    return settings().upload_dir / f"{document_id}.pdf"


def accept_file(filename: str, stream: BinaryIO) -> DocumentView:
    name = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]', "_", filename.replace("\\", "/").split("/")[-1]
    ).strip()
    if not name.lower().endswith(".pdf"):
        raise Problem(415, "Choose a PDF file.")
    name = name[:-4][:196] + ".pdf"
    identity = uid()
    path = path_for(identity)
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("xb") as out:
            while data := stream.read(1024 * 1024):
                if size == 0 and not data.startswith(b"%PDF-"):
                    raise Problem(415, "The file does not contain a PDF header.")
                size += len(data)
                if size > settings().max_upload_mb * 1024 * 1024:
                    raise Problem(
                        413, f"PDFs must be at most {settings().max_upload_mb} MB."
                    )
                digest.update(data)
                out.write(data)
        if not size:
            raise Problem(422, "This file is empty.")
        with transaction() as session:
            doc = Document(id=identity, name=name, digest=digest.hexdigest(), size=size)
            session.add(doc)
            session.flush()
            result = DocumentView.model_validate(doc)
        return result
    except Exception as exc:
        path.unlink(missing_ok=True)
        if isinstance(exc, IntegrityError):
            raise Problem(409, "This PDF is already in your library.") from None
        raise


def process(document_id: str):
    with index_lock:
        with transaction() as session:
            doc = session.get(Document, document_id)
            if not doc or doc.deleting or doc.status == "Ready":
                return
            doc.status = "Processing"
            name = doc.name
        pages = []
        try:
            pages = extract_pages(path_for(document_id))
            chunks = make_chunks(pages, document_id, name)
            if not chunks:
                raise UnreadablePDF(
                    "No readable text found. Run OCR on scanned pages and upload again."
                )
            # A restarted worker may have written part of an older batch.
            vectors.remove(document_id)
            vectors.upsert(chunks)
            status, count, error = "Ready", len(chunks), None
        except Exception as exc:
            status, count = "Failed", 0
            error = (
                str(exc)
                if isinstance(exc, UnreadablePDF)
                else (
                    "Indexing failed. Check the embedding model download and local storage, then delete and re-upload."
                )
            )
        with transaction() as session:
            doc = session.get(Document, document_id)
            if doc:
                doc.status, doc.chunks, doc.error, doc.pages = (
                    status,
                    count,
                    error,
                    len(pages),
                )


def delete(document_id: str):
    with index_lock:
        with transaction() as session:
            doc = session.get(Document, document_id)
            if not doc:
                raise Problem(404, "Document not found.")
            # Persist deletion intent first. Startup finishes interrupted cleanups.
            doc.deleting = True
        if settings().chroma_db_path.exists():
            vectors.remove(document_id)
        path_for(document_id).unlink(missing_ok=True)
        with transaction() as session:
            session.delete(session.get(Document, document_id))


def resume(pool: ThreadPoolExecutor):
    with transaction() as session:
        for doc in session.scalars(select(Document)):
            if doc.deleting:
                pool.submit(delete, doc.id)
            elif doc.status in ("Pending", "Processing"):
                pool.submit(process, doc.id)

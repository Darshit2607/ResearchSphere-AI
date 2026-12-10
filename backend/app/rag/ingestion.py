from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import settings


class UnreadablePDF(ValueError):
    pass


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def extract_pages(path: Path) -> list[str]:
    try:
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise UnreadablePDF(
                    "Unlock this password-protected PDF and upload it again."
                )
            return [(page.extract_text() or "").strip() for page in reader.pages]
    except UnreadablePDF:
        raise
    except Exception:
        raise UnreadablePDF(
            "This PDF could not be read. Export a fresh copy and try again."
        ) from None


def make_chunks(pages: list[str], document_id: str, name: str) -> list[Chunk]:
    config = settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
    )
    chunks = []
    # Split each page independently so every excerpt has a single, human-readable page.
    for page, text in enumerate(pages, start=1):
        for part in splitter.split_text(text):
            index = len(chunks)
            chunks.append(
                Chunk(
                    f"{document_id}:{index}",
                    part,
                    {
                        "document_id": document_id,
                        "name": name,
                        "page": page,
                        "chunk_index": index,
                    },
                )
            )
    return chunks

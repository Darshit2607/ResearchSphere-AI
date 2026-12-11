import asyncio
import json
from uuid import UUID

from fastapi import APIRouter, File, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select

from app.core.config import settings
from app.core.errors import Problem
from app.db import transaction, utcnow
from app.models import Conversation, Document, Message
from app.schemas import (
    ConversationView,
    CreateConversation,
    DocumentView,
    MessageView,
    Question,
    Rename,
)
from app.services import chat, documents
from app.rag import intelligence

router = APIRouter(prefix="/api")
visible_docs = (
    select(Document)
    .where(Document.deleting.is_(False))
    .order_by(Document.created_at.desc())
)
recent_chats = select(Conversation).order_by(Conversation.updated_at.desc())


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/settings")
def public_settings():
    config = settings()
    return dict(
        model=config.groq_model,
        embedding=config.embedding_model,
        chunk_size=config.chunk_size,
        overlap=config.chunk_overlap,
        top_k=config.retrieval_top_k,
        max_distance=config.retrieval_max_distance,
        context_chars=config.retrieval_context_chars,
        mmr_lambda=config.retrieval_mmr_lambda,
        max_upload_mb=config.max_upload_mb,
        groq_configured=bool(config.groq_api_key.get_secret_value()),
    )


@router.post("/documents", response_model=DocumentView, status_code=202)
def upload(request: Request, file: UploadFile = File(...)):
    doc = documents.accept_file(file.filename or "", file.file)
    request.app.state.pool.submit(documents.process, doc.id)
    return doc


@router.get("/documents", response_model=list[DocumentView])
def list_documents():
    with transaction() as session:
        return [
            DocumentView.model_validate(row) for row in session.scalars(visible_docs)
        ]


@router.get("/documents/{identity}", response_model=DocumentView)
def document(identity: str):
    with transaction() as session:
        row = session.get(Document, identity)
        if not row or row.deleting:
            raise Problem(404, "Document not found.")
        return DocumentView.model_validate(row)


@router.get("/documents/{identity}/preview")
def preview(identity: str):
    doc = document(identity)
    return FileResponse(
        documents.path_for(doc.id),
        media_type="application/pdf",
        filename=doc.name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post("/documents/{identity}/summary", response_model=intelligence.SummaryReport)
async def summarize(identity: str, request: intelligence.SummaryRequest):
    return await intelligence.summarize(identity, request)


@router.post("/comparisons", response_model=intelligence.ComparisonReport)
async def compare(request: intelligence.ComparisonRequest):
    return await intelligence.compare(request)


@router.delete("/documents/{identity}", status_code=204)
def delete_document(identity: str):
    documents.delete(identity)
    return Response(status_code=204)


@router.post("/conversations", response_model=ConversationView, status_code=201)
def create(data: CreateConversation):
    with transaction() as session:
        row = Conversation(title=data.title)
        session.add(row)
        session.flush()
        return ConversationView.model_validate(row)


@router.get("/conversations", response_model=list[ConversationView])
def conversations():
    with transaction() as session:
        return [
            ConversationView.model_validate(row)
            for row in session.scalars(recent_chats)
        ]


@router.patch("/conversations/{identity}", response_model=ConversationView)
def rename(identity: str, data: Rename):
    with transaction() as session:
        row = chat.require_conversation(session, identity)
        row.title, row.updated_at = data.title, utcnow()
        return ConversationView.model_validate(row)


@router.delete("/conversations/{identity}", status_code=204)
async def delete_conversation(identity: str):
    if identity in chat.active:
        raise Problem(
            409, "Stop the current response before deleting this conversation."
        )
    with transaction() as session:
        session.delete(chat.require_conversation(session, identity))
    return Response(status_code=204)


@router.get("/conversations/{identity}/messages", response_model=list[MessageView])
def messages(identity: str):
    with transaction() as session:
        chat.require_conversation(session, identity)
        rows = session.scalars(
            select(Message)
            .where(Message.conversation_id == identity)
            .order_by(Message.id)
        )
        return [MessageView.model_validate(row) for row in rows]


def begin(identity, data):
    if identity in chat.active:
        raise Problem(409, "An answer is already in progress.")
    prepared = chat.prepare(identity, data)
    chat.active[identity] = None
    return prepared


@router.post("/conversations/{identity}/messages", response_model=MessageView)
async def send(identity: str, data: Question):
    history, ids = begin(identity, data)

    async def ignore_progress(_):
        pass

    try:
        return await chat.run(identity, data, history, ids, ignore_progress)
    finally:
        del chat.active[identity]


class ChatStreamResponse(StreamingResponse):
    def __init__(self, events, identity: str, turn: chat.StreamingTurn):
        super().__init__(
            events,
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
        self.identity = identity
        self.turn = turn

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # A failed/cancelled ASGI send can leave the body iterator suspended at yield.
            await self.turn.stop(self.identity)


@router.post("/conversations/{identity}/stream")
async def stream(
    identity: str,
    data: Question,
    request: Request,
    turn_id: UUID | None = None,
    replaces: UUID | None = None,
):
    previous = chat.active.get(identity)
    if replaces is not None and previous is not None and previous.token == replaces:
        await previous.stop(identity)
    history, ids = begin(identity, data)
    queue = asyncio.Queue()

    async def progress(label):
        await queue.put(dict(type="status", text=label))

    async def produce():
        try:
            message = await chat.run(identity, data, history, ids, progress)
            await queue.put(
                dict(type="answer", message=message.model_dump(mode="json"))
            )
        except Exception as exc:
            await queue.put(
                dict(
                    type="error",
                    status=exc.status if isinstance(exc, Problem) else 500,
                    text=exc.message
                    if isinstance(exc, Problem)
                    else "Unable to complete this answer.",
                )
            )

    async def events():
        yield json.dumps(dict(type="status", text="Preparing conversation")) + "\n"
        while not await request.is_disconnected():
            try:
                event = await asyncio.wait_for(queue.get(), timeout=0.25)
            except TimeoutError:
                continue
            if event is None:
                break
            yield json.dumps(event) + "\n"

    task = asyncio.create_task(produce())
    task.add_done_callback(lambda _: queue.put_nowait(None))
    turn = chat.StreamingTurn(turn_id, task)
    chat.active[identity] = turn
    return ChatStreamResponse(events(), identity, turn)


@router.get("/dashboard")
def dashboard():
    with transaction() as session:
        counts = dict(
            session.execute(
                select(Document.status, func.count())
                .where(Document.deleting.is_(False))
                .group_by(Document.status)
            ).all()
        )
        return dict(
            documents=sum(counts.values()),
            chunks=session.scalar(
                select(func.sum(Document.chunks)).where(Document.deleting.is_(False))
            )
            or 0,
            conversations=session.scalar(
                select(func.count()).select_from(Conversation)
            ),
            questions=session.scalar(
                select(func.count()).select_from(Message).where(Message.role == "user")
            ),
            statuses={
                s: counts.get(s, 0)
                for s in ("Ready", "Processing", "Pending", "Failed")
            },
            recent_documents=[
                DocumentView.model_validate(r)
                for r in session.scalars(visible_docs.limit(4))
            ],
            recent_conversations=[
                ConversationView.model_validate(r)
                for r in session.scalars(recent_chats.limit(4))
            ],
        )

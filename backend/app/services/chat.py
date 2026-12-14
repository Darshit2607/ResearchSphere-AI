import asyncio
from contextlib import suppress
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select

from app.agents.workflow import answer
from app.core.config import settings
from app.core.errors import Problem
from app.db import transaction, utcnow
from app.models import Citation, Conversation, Document, Message, WebCitation
from app.schemas import MessageView, Question, WebSource


@dataclass
class StreamingTurn:
    token: UUID | None
    task: asyncio.Task

    async def stop(self, identity: str):
        if not self.task.cancelling():
            self.task.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await self.task
        finally:
            if active.get(identity) is self:
                del active[identity]


# Non-streaming turns also reserve the conversation, but cannot be replaced.
active: dict[str, StreamingTurn | None] = {}


def require_conversation(session, identity: str) -> Conversation:
    row = session.get(Conversation, identity)
    if not row:
        raise Problem(404, "Conversation not found.")
    return row


def prepare(identity: str, question: Question):
    with transaction() as session:
        require_conversation(session, identity)
        recent = session.scalars(
            select(Message)
            .where(Message.conversation_id == identity)
            .order_by(Message.id.desc())
            .limit(12)
        )
        remaining = settings().history_chars
        history = []
        for message in recent:
            content = message.content[-remaining:]
            history.append(dict(role=message.role, content=content))
            if message.web_citations:
                history[-1]["source"] = "web"
            remaining -= len(content)
            if not remaining:
                break
    return history[::-1], question.document_ids


async def run(identity, question, history, ids, progress) -> MessageView:
    text, sources = await answer(question.question, history, ids, progress)
    with transaction() as session:
        conversation = require_conversation(session, identity)
        if conversation.title == "New conversation":
            conversation.title = question.question[:80]
        conversation.updated_at = utcnow()
        session.add(
            Message(conversation_id=identity, role="user", content=question.question)
        )
        assistant = Message(conversation_id=identity, role="assistant", content=text)
        session.add(assistant)
        for source in sources:
            if isinstance(source, WebSource):
                assistant.web_citations.append(WebCitation(**source.model_dump(exclude_none=True)))
                continue
            record = source.model_dump()
            if source.document_id and not session.get(Document, source.document_id):
                record["document_id"] = None
            assistant.pdf_citations.append(Citation(**record))
        session.flush()
        return MessageView.model_validate(assistant)

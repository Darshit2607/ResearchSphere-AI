from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Record(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class DocumentView(Record):
    id: str
    name: str
    size: int
    pages: int
    chunks: int
    status: Literal["Pending", "Processing", "Ready", "Failed"]
    error: str | None
    created_at: datetime


class ConversationView(Record):
    id: str
    title: str
    updated_at: datetime


Title = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)
]


class Rename(BaseModel):
    title: Title


class CreateConversation(BaseModel):
    title: Title = "New conversation"


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
    document_ids: list[str] | None = Field(default=None, max_length=1000)


class Source(Record):
    ref: int
    document_id: str | None
    name: str
    page: int
    excerpt: str


class WebSource(Record):
    ref: int
    name: str
    url: str
    excerpt: str
    document_id: None = None
    page: None = None


class MessageView(Record):
    id: int
    role: str
    content: str
    created_at: datetime
    citations: list[Source | WebSource]

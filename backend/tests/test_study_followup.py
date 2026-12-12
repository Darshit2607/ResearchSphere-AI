import json
import os
import re
from pathlib import Path

import pytest
from groq import RateLimitError

from app.agents import routing
from app.rag import intelligence, pipeline
from app.services import vectors
from app.services.vectors import embed as production_embed
from conftest import pdf_bytes, settled, upload


QUESTIONS = (
    "How many students participated in this study?",
    "How long did it last?",
    "Summarize this research paper in detail.",
    "Compare these two research papers.",
    "How many students participated in each study?",
)


def study_pdf(study):
    fixture = os.getenv(f"STUDY_{study}_TEST_PDF")
    if fixture:
        return Path(fixture).read_bytes()
    pages = {
        "A": (
            "A fictional study of 120 university students over 8 weeks. Students used an AI tutor "
            "for mathematics practice. The comparison group used conventional study materials.",
            "The AI tutor group improved test scores by 18 percentage points. The comparison group "
            "improved by 8 percentage points. Student satisfaction with the AI tutor was 85%.",
            "The study recommends AI tutors for independent practice. Researchers conclude that "
            "immediate personalized feedback improves learning. Limitations include a short study duration and a single university.",
        ),
        "B": (
            "A fictional study of 200 university students over 12 weeks. Students used an AI tutor "
            "for mathematics practice. The comparison group received teacher-led support.",
            "The AI tutor group improved test scores by 6 percentage points. The teacher-led group "
            "improved by 14 percentage points. Student satisfaction with the AI tutor was 60%.",
            "The study recommends teacher-led support rather than independent AI tutoring. Researchers "
            "conclude that AI feedback alone is insufficient for complex problems. Limitations include "
            "differences in student preparation and a single university.",
        ),
    }
    return pdf_bytes(*(f"AI Tutors in Education: Study {study}. {page}" for page in pages[study]))


def exercise_conversation(client, monkeypatch):
    ids = []
    for study in ("A", "B"):
        doc = upload(client, f"study_{study.lower()}.pdf", study_pdf(study)).json()["id"]
        assert settled(client, doc)["status"] == "Ready"
        ids.append(doc)
    classify = routing.classify_intent
    intents = []

    async def observed_classification(question, history):
        decision = await classify(question, history)
        intents.append(decision.intent)
        return decision

    monkeypatch.setattr(routing, "classify_intent", observed_classification)
    cid = client.post("/api/conversations", json={}).json()["id"]
    url = f"/api/conversations/{cid}"
    replies = []
    for index, question in enumerate(QUESTIONS):
        response = client.post(url + "/stream", json={
            "question": question, "document_ids": ids[:1] if index < 3 else ids,
        })
        event = json.loads(response.text.splitlines()[-1])
        assert event["type"] == "answer", event
        replies.append(event["message"])
    assert intents == ["document_qa", "document_qa", "summarization", "comparison", "document_qa"]
    assert "120" in replies[0]["content"] and "8" in replies[1]["content"]
    assert replies[2]["citations"] and {s["document_id"] for s in replies[3]["citations"]} == set(ids)
    assert "contradictory findings" not in replies[3]["content"].lower()
    answer = replies[-1]
    for doc, count in zip(ids, ("120", "200")):
        lines = [line for line in answer["content"].splitlines() if count in line]
        assert len(lines) == 1, answer
        refs = {int(ref) for ref in re.findall(r"\[(\d+)\]", lines[0])}
        assert any(s["ref"] in refs and s["document_id"] == doc and s["page"] == 1
                   and count in s["excerpt"] for s in answer["citations"]), answer
    assert client.get(url + "/messages").json()[1::2] == replies


def test_study_followup_recovers_lost_retrieval_and_uncited_claim(client, monkeypatch):
    # Make the observed "sample sizes" rewrite orthogonal to every indexed page.
    # All other searches and the document filter, cutoff and MMR use real Chroma.
    def embed(texts):
        def vector(text):
            if "sample sizes" in text:
                return [0, 0, 0, 1]
            if "percentage points" in text:
                return [0, 1, 0, 0]
            if "recommends" in text:
                return [0, 0, 1, 0]
            return [1, 0, 0, 0]
        return [vector(t) for t in texts]

    async def classify(question, history):
        i = QUESTIONS.index(question)
        assert [m["content"] for m in history if m["role"] == "user"] == list(QUESTIONS[:i])
        intent = ("document_qa", "document_qa", "summarization", "comparison", "document_qa")[i]
        return routing.Classification(intent=intent, summary_mode="detailed")

    async def structured(schema, task, evidence):
        if schema is intelligence.ComparisonSections:
            return schema(**{key: [] for key in schema.model_fields})
        first = evidence[0]
        fact = dict(text=first["text"], refs=first["refs"])
        if schema is intelligence.DocumentParameters:
            fact["parameter"] = "Participants"
        return schema(points=[fact])

    drafts = []

    async def generate(prompt, values):
        q = values["question"]
        if prompt is pipeline.REWRITE:
            return "What were the sample sizes of study_a.pdf and study_b.pdf?" if q == QUESTIONS[-1] else q
        if q == QUESTIONS[0]:
            return "120 students participated [1]."
        if q == QUESTIONS[1]:
            return "The study lasted 8 weeks [1]."
        assert q == values["query"] == QUESTIONS[-1]
        refs = {s["filename"]: s["ref"] for s in json.loads(values["sources"]) if s["page"] == 1}
        a = f"- study_a.pdf: 120 students [{refs['study_a.pdf']}]."
        b = "- study_b.pdf: 200 students"
        drafts.append(prompt)
        return a + "\n" + (b if len(drafts) == 1 else f"{b} [{refs['study_b.pdf']}].")

    monkeypatch.setattr(vectors, "embed", embed)
    monkeypatch.setattr(routing, "classify_intent", classify)
    monkeypatch.setattr(intelligence, "structured", structured)
    monkeypatch.setattr(pipeline, "generate", generate)
    exercise_conversation(client, monkeypatch)
    assert len(drafts) == 2


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Real embeddings and Groq")
def test_live_study_followup(client, monkeypatch, live_quota_backoff):
    monkeypatch.setattr(vectors, "embed", production_embed)
    vectors._model()
    exercise_conversation(client, monkeypatch)


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Groq comparison check")
def test_live_comparison_reports_incompatible_findings_under_identical_conditions(client, live_quota_backoff):
    ids = []
    for direction in ("increased", "decreased"):
        data = pdf_bytes("Both teams analyzed the same 120 students, identical tutor and control groups, "
                         "same eight-week trial, same math exam and same scoring method. "
                         f"Relative to the control group the tutor {direction} mean exam scores by 10 points.")
        doc = upload(client, direction + ".pdf", data).json()["id"]
        assert settled(client, doc)["status"] == "Ready"
        ids.append(doc)
    response = client.post("/api/comparisons", json={"document_ids": ids})
    assert response.status_code == 200
    report = response.json()
    sources = {s["ref"]: s["document_id"] for s in report["citations"]}
    assert any({sources[r] for r in claim["refs"]} == set(ids) for claim in report["contradictory_findings"])


@pytest.fixture
def live_quota_backoff(monkeypatch):
    # Back-to-back test turns can exhaust Groq's per-minute quota. Retry only
    # rejected provider calls, never a generated answer or a conversation turn.
    invoke = pipeline.invoke

    async def invoke_with_backoff(chain, values):
        limited = chain.with_retry(retry_if_exception_type=(RateLimitError,), stop_after_attempt=3,
                                   exponential_jitter_params={"initial": 15, "max": 45})
        return await invoke(limited, values)

    monkeypatch.setattr(pipeline, "invoke", invoke_with_backoff)

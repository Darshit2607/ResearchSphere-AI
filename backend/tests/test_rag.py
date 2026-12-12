import asyncio
import os
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import SecretStr

from app.core.config import settings
from app.rag import pipeline
from app.rag.ingestion import Chunk, extract_pages, make_chunks
from conftest import pdf_bytes


def test_extraction_chunk_boundaries_and_metadata(tmp_path):
    path = tmp_path / "pages.pdf"
    path.write_bytes(pdf_bytes("maple " * 190, "ocean currents"))
    pages = extract_pages(path)
    assert len(pages) == 2 and pages[1] == "ocean currents"
    chunks = make_chunks(pages, "doc", "pages.pdf")
    assert len(chunks) > 3
    assert len(set(c.id for c in chunks)) == len(chunks)
    assert chunks == make_chunks(pages, "doc", "pages.pdf")
    assert all(0 < len(c.text) <= 500 for c in chunks)
    assert chunks[-1].metadata == dict(
        document_id="doc", name="pages.pdf", page=2, chunk_index=len(chunks) - 1
    )
    assert all(c.metadata["page"] == 1 for c in chunks[:-1])


def test_rewrite_uses_history_but_skips_first_turn(monkeypatch):
    calls = []

    def fake_model(**_):
        calls.append(True)
        return FakeListChatModel(responses=["How are maple seeds dispersed?"])

    monkeypatch.setattr(pipeline, "ChatGroq", fake_model)
    monkeypatch.setattr(settings(), "groq_api_key", SecretStr("local-test"))
    assert asyncio.run(pipeline.rewrite("What is a maple?", [])) == "What is a maple?"
    assert not calls
    assert (
        asyncio.run(
            pipeline.rewrite(
                "How are its seeds dispersed?",
                [{"role": "user", "content": "What is a maple?"}],
            )
        )
        == "How are maple seeds dispersed?"
    )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Missing reference",
        "Scores improved by 18 and 8 percentage points.",
        "Unsupported [3]",
        "Mixed [1] [99]",
        "Invalid [0]",
        "Group [1, 2]",
        "Nonstandard [01]",
        "Unsupported 【3】",
        "Mixed [1] 【99】",
        "Zero 【0】",
        "Nonstandard 【01】",
        "Malformed [1] 【1, 2】",
        "Negative [1] 【-1】",
    ],
)
def test_rejects_invalid_citations(text):
    chunk = Chunk("a", "excerpt", dict(document_id="doc", name="source.pdf", page=1))
    assert pipeline.validate_answer(text, [chunk]) == (
        pipeline.INSUFFICIENT,
        [],
    )


@pytest.mark.parametrize(
    ("text", "expected", "refs"),
    [
        ("Improved by 18 points [1].", "Improved by 18 points [1].", [1]),
        ("Improved by 18 points【1】.", "Improved by 18 points[1].", [1]),
        ("Second [2]. Repeated [2].", "Second [2]. Repeated [2].", [2]),
        ("Two sources 【2】[1]【2】.", "Two sources [2][1][2].", [1, 2]),
    ],
)
def test_valid_citations_map_to_exact_retrieval_order(text, expected, refs):
    chunks = [
        Chunk(
            str(i), f"excerpt {i}", dict(document_id="doc", name="source.pdf", page=i)
        )
        for i in (1, 2)
    ]
    answer, sources = pipeline.validate_answer(text, chunks)
    assert answer == expected
    assert [(s.ref, s.page, s.excerpt) for s in sources] == [
        (ref, ref, f"excerpt {ref}") for ref in refs
    ]


def test_answer_prompt_distinguishes_a_contradicted_premise_from_missing_evidence():
    system, _ = pipeline.ANSWER.format_messages(
        history="[]", sources="[]", question="Why did scores fall?", query="Did scores fall?"
    )
    assert "correct it, cite the correction" in system.content
    assert "omission alone does not disprove a premise" in system.content
    assert "exact source unit and precision" in system.content
    assert "Percentages and percentage points are distinct" in system.content
    assert system.content.endswith(pipeline.INSUFFICIENT)


@pytest.mark.parametrize("answer", [
    "study_a.pdf: 120 students [1].\nstudy_b.pdf: 200 students.",
    "study_a.pdf: 120 students [1]. study_b.pdf: 200 students.",
    "study_a.pdf: 120 students.\nstudy_b.pdf: 200 students.\n[1][2]",
    "study_a.pdf: 120 students [2].\nstudy_b.pdf: 200 students [1].",
    "study_a.pdf: 120 students [1].",
])
def test_each_study_requires_local_citations_from_both_documents(answer):
    chunks = [
        Chunk(doc, f"{count} students", dict(document_id=doc, name=f"study_{doc}.pdf", page=1))
        for doc, count in [("a", 120), ("b", 200)]
    ]
    assert pipeline.validate_answer(answer, chunks, per_document=True) == (pipeline.INSUFFICIENT, [])


def test_repeated_uncited_claim_abstains_without_attaching_a_reference(monkeypatch):
    chunks = [
        Chunk(doc, f"{count} students", dict(document_id=doc, name=f"study_{doc}.pdf", page=1))
        for doc, count in [("a", 120), ("b", 200)]
    ]
    generate = AsyncMock(return_value="- study_a.pdf: 120 students [1].\n- study_b.pdf: 200 students.")
    monkeypatch.setattr(pipeline, "generate", generate)
    question = "How many students participated in each study?"
    result = asyncio.run(pipeline.answer_from_evidence(question, question, chunks, AsyncMock()))
    assert generate.await_count == 2 and result == (pipeline.INSUFFICIENT, [])


def test_partial_rewrite_uses_original_only_when_document_coverage_improves(monkeypatch):
    question = "How many students participated in each study?"
    rewritten = "What were their sample sizes?"
    history = [{"role": "user", "content": "Compare the studies."}]
    a, b = [Chunk(doc, doc, dict(document_id=doc, name=doc, page=1)) for doc in ("A", "B")]
    monkeypatch.setattr(pipeline, "rewrite", AsyncMock(return_value=rewritten))
    for original_hits, expected in [([a, b], (question, [a, b])), ([], (rewritten, [a]))]:
        def search(query, ids):
            assert ids == ["A", "B"]
            return [a] if query == rewritten else original_hits

        monkeypatch.setattr(pipeline.vectors, "retrieve", search)
        assert asyncio.run(pipeline.retrieve_evidence(question, history, ["A", "B"], AsyncMock())) == expected


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Opt-in Groq prompt checks")
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Why did test scores decline?", ("18 percentage points",)),
        ("Report the test score improvement and the satisfaction rate.", ("18 percentage points", "85%")),
        ("What was the dropout rate?", ()),
    ],
)
def test_live_answer_grounding_and_units(question, expected):
    excerpt = "Test scores increased by 18 percentage points. The satisfaction rate was 85%."
    chunk = Chunk("study:0", excerpt, dict(document_id="study", name="study.pdf", page=1))
    async def progress(_):
        pass

    answer, citations = asyncio.run(pipeline.answer_from_evidence(question, question, [chunk], progress))
    if not expected:
        assert (answer, citations) == (pipeline.INSUFFICIENT, [])
        return
    assert [source.excerpt for source in citations] == [excerpt]
    plain = " ".join(answer.replace("*", "").lower().split()).replace(" %", "%")
    for quantity in expected:
        assert quantity in plain
    if "decline" in question:
        assert any(word in plain for word in ("increas", "improv", "rose", "went up", "gain"))
    assert "18%" not in plain and "85 percentage points" not in plain

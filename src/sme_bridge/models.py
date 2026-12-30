from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    page: int | None = None
    section: str | None = None
    metadata: dict = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class ConfidenceBreakdown(BaseModel):
    # ensemble_agreement is None when it could not be MEASURED (fewer than two models
    # answered). Storing 0.0 in that case would claim the models disagreed, which is a
    # different and much stronger statement than "we do not know".
    # citation_coverage is None when the answer was copied out of the documents: the text
    # supports itself, so the figure would always be 1.0 and mean nothing.
    retrieval_support: float
    ensemble_agreement: float | None
    citation_coverage: float | None
    # How much of what the QUESTION asks about appears in the best source, rare words
    # counting most. None only in breakdowns recorded before it was measured.
    question_coverage: float | None = None
    composite: float
    # composite is a raw evidence score, NOT a probability. It only becomes a probability
    # once mapped through a fitted calibrator, at which point calibrated is set True.
    calibrated: bool = False
    components: dict = Field(default_factory=dict)

    def measured(self) -> dict[str, float]:
        """The evidence that was measured. Anything that is None was not."""
        names = (
            "retrieval_support",
            "question_coverage",
            "citation_coverage",
            "ensemble_agreement",
        )
        return {n: v for n in names if (v := getattr(self, n)) is not None}


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    page: int | None
    quoted_span: str
    # The headings above it, when the document has any.
    section: str | None = None


class Answer(BaseModel):
    text: str
    confidence: ConfidenceBreakdown
    citations: list[Citation]
    answered: bool
    model_versions: dict = Field(default_factory=dict)
    # The recorded gap, when the question was not answered.
    gap_id: str | None = None
    # When it was not answered: the passage that came closest. Not an answer, and to be shown as
    # what it is, so that the person who asked can see for themselves whether it helps.
    closest: Citation | None = None
    # The question before it was needed to make sense of this one.
    follow_up: bool = False


class KnowledgeGap(BaseModel):
    gap_id: str
    query: str
    asked_at: datetime
    confidence: ConfidenceBreakdown
    sme_question: str
    retrieved_chunk_ids: list[str]
    status: Literal["open", "answered", "indexed", "withdrawn"]
    # How many people wait for it: the same open question is not put to the expert twice.
    asked: int = 1
    # Whose rules the question is about. The expert's answer counts for the same region only.
    region: str | None = None
    sme_answer: str | None = None
    answered_at: datetime | None = None
    answered_by: str | None = None
    indexed_at: datetime | None = None

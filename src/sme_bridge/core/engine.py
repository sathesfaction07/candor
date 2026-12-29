import logging
import re
import uuid
from collections.abc import Callable
from datetime import datetime

from sme_bridge.core.citations import cite, extract_citations
from sme_bridge.core.confidence import compute_confidence
from sme_bridge.core.ensemble import EnsembleClient
from sme_bridge.core.gate import Gate, GateDecision, ThresholdGate
from sme_bridge.core.ledger import GapLedger
from sme_bridge.core.prompts import ANSWERING_SYSTEM, ANSWERING_USER_TEMPLATE, NOT_IN_DOCUMENTS
from sme_bridge.core.question import generate_sme_question
from sme_bridge.models import Answer, Chunk, ConfidenceBreakdown, KnowledgeGap, RetrievedChunk
from sme_bridge.retrieval.base import RetrievalBackend
from sme_bridge.words import content_words

logger = logging.getLogger(__name__)

PASSAGE_LENGTH = 400
# After a sentence or at a line break, but not between a list number and its item.
_PARTS = re.compile(r"(?<=[.!?])(?<!\d\.)\s+|\n+")
_WANTS_A_FIGURE = re.compile(
    r"\bhow (long|many|much|old|often|big|small|large|heavy|high|far|soon)\b"
    r"|\b(dimensions?|temperatures?|limits?|minimum|maximum|sizes?|weights?|percentage)\b",
    re.IGNORECASE,
)
_LIST_NUMBER = re.compile(r"^\d+\.\s")
# Enough to choose between passages that are otherwise close, not to outvote the words.
FIGURE_BONUS = 0.3


class Engine:
    def __init__(
        self,
        retrieval: RetrievalBackend,
        ledger: GapLedger,
        ensemble: EnsembleClient | None = None,
        gate: Gate | None = None,
        question_generator: Callable[[str], str] | None = None,
    ):
        self.retrieval = retrieval
        self.ledger = ledger
        self.ensemble = ensemble
        self.gate = gate or ThresholdGate()
        self.question_generator = question_generator

    def answer(self, query: str, top_k: int = 5) -> Answer:
        retrieved = self.retrieval.search(query, top_k=top_k)
        if not retrieved:
            return self._abstain_no_results(query)
        # Best supporting evidence, not the mean: averaging over top_k means retrieving one
        # extra weak chunk LOWERS confidence, which is backwards.
        retrieval_support = max(r.score for r in retrieved)
        coverage = [self._question_coverage(query, r.chunk.text) for r in retrieved]
        said_not_there = False
        if self.ensemble:
            context = "\n\n".join([f"[{r.chunk.doc_id}]\n{r.chunk.text}" for r in retrieved])
            answers, agreement = self.ensemble.query(
                ANSWERING_SYSTEM, ANSWERING_USER_TEMPLATE.format(context=context, query=query)
            )
            said_not_there = any(NOT_IN_DOCUMENTS in a.upper() for a in answers)
            answer_text = answers[0] if answers else ""
            citations, citation_coverage = extract_citations(answer_text, retrieved)
        else:
            # The source that covers most of the question, not merely the most similar one.
            best = max(range(len(retrieved)), key=lambda i: self._answers_best(query, retrieved[i]))
            source = retrieved[best]
            passage = self._passage(query, source)
            answer_text = f"Based on {source.chunk.doc_id}: {passage}"
            citations, agreement, citation_coverage = [cite(source, passage)], None, None
        confidence = compute_confidence(
            retrieval_support, citation_coverage, agreement, max(coverage)
        )
        if said_not_there:
            decision = GateDecision(False, "A model read the documents and found no answer in them")
        elif not answer_text:
            decision = GateDecision(False, "No model answered")
        else:
            decision = self.gate.decide(confidence)
        if decision.calibrated:
            confidence.calibrated = True
            confidence.components["calibrated_probability"] = decision.probability
        confidence.components["gate_reason"] = decision.reason
        if decision.should_answer:
            return Answer(
                text=answer_text, confidence=confidence, citations=citations, answered=True
            )
        sme_question = generate_sme_question(query, retrieved, confidence, self.question_generator)
        return self._abstain(query, confidence, sme_question, retrieved)

    def _question_coverage(self, query: str, text: str) -> float:
        """How much of what the question asks about is in the text, rare words counting most."""
        asked = content_words(query)
        if not asked:
            return 0.0
        weight = {w: self.retrieval.rarity(w) for w in asked}
        return sum(weight[w] for w in asked & content_words(text)) / sum(weight.values())

    def _fit(self, query: str, part: str) -> float:
        """How well one passage answers. "How long" is not answered by a line with no number."""
        fit = self._question_coverage(query, part)
        if _WANTS_A_FIGURE.search(query) and re.search(r"\d", _LIST_NUMBER.sub("", part)):
            fit += FIGURE_BONUS
        return fit

    def _answers_best(self, query: str, r: RetrievedChunk) -> tuple[float, float, float]:
        best_part = max(self._fit(query, p) for p in _PARTS.split(r.chunk.text) if p.strip())
        return self._question_coverage(query, r.chunk.text), best_part, r.score

    def _passage(self, query: str, source: RetrievedChunk) -> str:
        """The part of the source that answers, rather than its first 200 letters."""
        text = source.chunk.text
        if source.chunk.metadata.get("source") == "sme":
            return text.split("Answer: ", 1)[-1]
        # Lines are kept whole as well as sentences, because procedures are written as lists.
        parts = [p.strip() for p in _PARTS.split(text) if p.strip()]
        best = max(range(len(parts)), key=lambda i: self._fit(query, parts[i]))
        passage = parts[best]
        for part in parts[best + 1 :]:
            if len(passage) + len(part) >= PASSAGE_LENGTH:
                break
            passage += " " + part
        return passage

    def _abstain(
        self,
        query: str,
        confidence: ConfidenceBreakdown,
        sme_question: str,
        retrieved: list[RetrievedChunk],
    ) -> Answer:
        gap = KnowledgeGap(
            gap_id=str(uuid.uuid4()),
            query=query,
            asked_at=datetime.now(),
            confidence=confidence,
            sme_question=sme_question,
            retrieved_chunk_ids=[r.chunk.chunk_id for r in retrieved],
            status="open",
        )
        self.ledger.record(gap)
        return Answer(
            text=sme_question,
            confidence=confidence,
            citations=[],
            answered=False,
            gap_id=gap.gap_id,
        )

    def _abstain_no_results(self, query: str) -> Answer:
        confidence = ConfidenceBreakdown(
            retrieval_support=0.0,
            ensemble_agreement=None,
            citation_coverage=None,
            composite=0.0,
            components={
                "components_available": [],
                "gate_reason": "No documents were retrieved, so there was no evidence to weigh",
            },
        )
        question = f"No relevant documents found for: {query}. Please provide information."
        return self._abstain(query, confidence, question, [])

    def ingest_sme_answer(self, gap_id: str, sme_answer: str, answered_by: str = "sme") -> None:
        self.ledger.mark_answered(gap_id, sme_answer, answered_by)
        gap = self.ledger.get(gap_id)
        if not gap:
            return
        chunk = Chunk(
            chunk_id=f"sme-{gap_id}",
            doc_id=f"sme_answer_{gap_id}",
            text=f"Question: {gap.query}\n\nAnswer: {sme_answer}",
            metadata={"source": "sme", "gap_id": gap_id},
        )
        # Only called indexed if it really can be found now. A managed knowledge base cannot be
        # added to from here, and says so by returning 0.
        if self.retrieval.index([chunk]):
            self.ledger.mark_indexed(gap_id)

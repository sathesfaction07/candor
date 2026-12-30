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
from sme_bridge.models import (
    Answer,
    Chunk,
    Citation,
    ConfidenceBreakdown,
    KnowledgeGap,
    RetrievedChunk,
)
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
# A line in a document for the words people really use, such as "Also asked as: sold out".
_OTHER_WORDS = re.compile(r"also asked as:", re.IGNORECASE)
_LIST_NUMBER = re.compile(r"^\d+\.\s")
# "And how often is that checked?" can't be answered without the question before it.
_POINTS_BACK = re.compile(
    r"^(and|or|but|so|then|what about|how about)\b"
    r"|\b(it|its|that|this|these|those|they|them|their|one|ones|same)\b",
    re.IGNORECASE,
)
FOLLOW_UP_WORDS = 3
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

    def answer(
        self, query: str, top_k: int = 5, region: str | None = None, before: str | None = None
    ) -> Answer:
        """The answer, or a recorded question for an expert.

        `before` is the question asked just before this one. It is used only if this one points
        back to it."""
        answer, retrieved = self._weigh(query, top_k, region)
        if before and self._points_back(query):
            new = content_words(query)
            # "How old can it be?" alone matches any rule about age. One word is not enough.
            if not answer.answered or len(new) < 2:
                query = f"{before.strip()} {query.strip()}"
                answer, retrieved = self._weigh(query, top_k, region)
                answer.follow_up = True
                # What is new in this question must be in the source too. Otherwise the question
                # before it would simply be answered a second time.
                if answer.answered and not (new and new <= self._cited_words(answer, retrieved)):
                    answer = self._not_after_all(answer, "The source is about the question before")
        if answer.answered:
            return answer
        return self._abstain(query, answer, retrieved, region)

    @staticmethod
    def _cited_words(answer: Answer, retrieved: list[RetrievedChunk]) -> set[str]:
        cited = {c.chunk_id for c in answer.citations}
        return {
            w for r in retrieved if r.chunk.chunk_id in cited for w in content_words(r.chunk.text)
        }

    @staticmethod
    def _not_after_all(answer: Answer, reason: str) -> Answer:
        answer.confidence.components["gate_reason"] = reason
        return Answer(
            text="",
            confidence=answer.confidence,
            citations=[],
            answered=False,
            closest=answer.citations[0] if answer.citations else None,
            follow_up=answer.follow_up,
        )

    def _points_back(self, query: str) -> bool:
        few = len(content_words(query)) <= FOLLOW_UP_WORDS
        return few and bool(_POINTS_BACK.search(query.strip()))

    def _weigh(
        self, query: str, top_k: int, region: str | None
    ) -> tuple[Answer, list[RetrievedChunk]]:
        """The best answer there is and whether the evidence is enough. Records nothing."""
        retrieved = self.retrieval.search(query, top_k=top_k, region=region)
        if not retrieved:
            return self._nothing_found(), []
        # Best supporting evidence, not the mean: averaging over top_k means retrieving one
        # extra weak chunk LOWERS confidence, which is backwards.
        retrieval_support = max(r.score for r in retrieved)
        coverage = [self._question_coverage(query, r.chunk.text) for r in retrieved]
        said_not_there = False
        elsewhere: set[str] = set()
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
            # "The lab report is in Chinese": this passage is about lab reports, but another one
            # is about Chinese. A copied answer comes from one passage, so it can't be sure.
            missing = content_words(query) - content_words(source.chunk.text)
            elsewhere = {w for r in retrieved for w in missing & content_words(r.chunk.text)}
            answer_text = passage
            citations, agreement, citation_coverage = [cite(source, passage)], None, None
        confidence = compute_confidence(
            retrieval_support, citation_coverage, agreement, max(coverage)
        )
        if said_not_there:
            decision = GateDecision(False, "A model read the documents and found no answer in them")
        elif elsewhere:
            words = ", ".join(w for w in re.findall(r"\w+", query) if content_words(w) & elsewhere)
            decision = GateDecision(False, f"Another passage is about part of this: {words}")
        elif not answer_text:
            decision = GateDecision(False, "No model answered")
        else:
            decision = self.gate.decide(confidence)
        if decision.calibrated:
            confidence.calibrated = True
            confidence.components["calibrated_probability"] = decision.probability
        confidence.components["gate_reason"] = decision.reason
        answer = Answer(
            text=answer_text if decision.should_answer else "",
            confidence=confidence,
            citations=citations if decision.should_answer else [],
            closest=None if decision.should_answer else self._closest(query, retrieved),
            answered=decision.should_answer,
        )
        return answer, retrieved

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

    def _closest(self, query: str, retrieved: list[RetrievedChunk]) -> Citation:
        source = max(retrieved, key=lambda r: self._answers_best(query, r))
        return cite(source, self._passage(query, source))

    def _answers_best(self, query: str, r: RetrievedChunk) -> tuple[float, float, float]:
        best_part = max(self._fit(query, p) for p in self._parts(r.chunk))
        return self._question_coverage(query, r.chunk.text), best_part, r.score

    def _parts(self, chunk: Chunk) -> list[str]:
        """What can be quoted. Lines count as well as sentences: procedures are often lists."""
        # Headings and "Also asked as" lines help to find a passage, but they answer nothing.
        text = chunk.text.removeprefix(chunk.metadata.get("head", ""))
        parts = [p.strip() for p in _PARTS.split(text) if p.strip()]
        return [p for p in parts if not _OTHER_WORDS.match(p)] or [chunk.text]

    def _passage(self, query: str, source: RetrievedChunk) -> str:
        """The part of the source that answers, rather than its first 200 letters."""
        text = source.chunk.text
        if source.chunk.metadata.get("source") == "sme":
            return text.split("Answer: ", 1)[-1]
        parts = self._parts(source.chunk)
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
        refused: Answer,
        retrieved: list[RetrievedChunk],
        region: str | None,
        sme_question: str | None = None,
    ) -> Answer:
        own_question = sme_question is not None
        if sme_question is None and retrieved:
            sme_question = generate_sme_question(
                query, retrieved, refused.confidence, self.question_generator
            )
        same = " ".join(query.lower().split())
        for open_gap in self.ledger.list_open():
            if (
                " ".join(open_gap.query.lower().split()) == same
                and open_gap.region == region
                and not own_question
            ):
                self.ledger.ask_again(open_gap.gap_id)
                known = {"text": open_gap.sme_question, "gap_id": open_gap.gap_id}
                return refused.model_copy(update=known)
        gap = KnowledgeGap(
            gap_id=str(uuid.uuid4()),
            query=query,
            asked_at=datetime.now(),
            confidence=refused.confidence,
            sme_question=sme_question
            or f"No relevant documents found for: {query}. Please provide information.",
            retrieved_chunk_ids=[r.chunk.chunk_id for r in retrieved],
            status="open",
            region=region,
        )
        self.ledger.record(gap)
        return refused.model_copy(update={"text": gap.sme_question, "gap_id": gap.gap_id})

    def not_helpful(
        self, query: str, given: str, confidence: ConfidenceBreakdown, note: str, region: str | None
    ) -> str:
        """Someone says that an answer didn't help. An expert gets the question after all."""
        said = f'They wrote: "{note}"' if note else "They didn't say why."
        question = (
            f'A user asked: "{query}"\n\nThis was the answer: "{given}"\n\n'
            f"The user says it didn't help. {said}\n\nPlease answer the question. Your answer will "
            "be added to the knowledge base, so please make it self-contained."
        )
        refused = Answer(text="", confidence=confidence, citations=[], answered=False)
        return self._abstain(query, refused, [], region, question).gap_id or ""

    def _nothing_found(self) -> Answer:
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
        return Answer(text="", confidence=confidence, citations=[], answered=False)

    def ingest_sme_answer(self, gap_id: str, sme_answer: str, answered_by: str = "sme") -> None:
        self.ledger.mark_answered(gap_id, sme_answer, answered_by)
        gap = self.ledger.get(gap_id)
        if not gap:
            return
        chunk = Chunk(
            chunk_id=f"sme-{gap_id}",
            doc_id=f"sme_answer_{gap_id}",
            text=f"Question: {gap.query}\n\nAnswer: {sme_answer}",
            metadata={"source": "sme", "gap_id": gap_id, "region": gap.region},
        )
        # Only called indexed if it really can be found now. A managed knowledge base cannot be
        # added to from here, and says so by returning 0.
        if self.retrieval.index([chunk]):
            self.ledger.mark_indexed(gap_id)

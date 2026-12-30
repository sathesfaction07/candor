import logging
from collections.abc import Callable

from sme_bridge.core.prompts import SME_QUESTION_GENERATION
from sme_bridge.models import ConfidenceBreakdown, RetrievedChunk

logger = logging.getLogger(__name__)


def generate_sme_question(
    query: str,
    retrieved: list[RetrievedChunk],
    confidence: ConfidenceBreakdown,
    llm_generate: Callable[[str], str] | None = None,
) -> str:
    context = "\n\n".join(
        f"[{r.chunk.doc_id}, page {r.chunk.page}]\n{r.chunk.text}" for r in retrieved
    )
    prompt = SME_QUESTION_GENERATION.format(
        query=query, context=context, evidence=_evidence_lines(confidence)
    )
    if llm_generate:
        try:
            return llm_generate(prompt)
        except Exception as e:
            logger.warning(f"LLM question generation failed, using fallback: {e}")
    return _fallback_question(query, retrieved, confidence)


def _evidence_lines(confidence: ConfidenceBreakdown) -> str:
    return "\n".join(
        f"- {name.replace('_', ' ')}: {score:.2f}" for name, score in confidence.measured().items()
    )


def _fallback_question(
    query: str,
    retrieved: list[RetrievedChunk],
    confidence: ConfidenceBreakdown,
) -> str:
    places = [r.chunk.section or r.chunk.doc_id for r in retrieved[:3]]
    docs = ", ".join(dict.fromkeys(places)) or "no documents"
    measured = confidence.measured()
    # Similarity is low on its scale even for a good match, so it is only the thing to talk about
    # when most of the question is missing as well.
    if measured.get("question_coverage", 0) >= 0.5 and len(measured) > 1:
        measured.pop("retrieval_support", None)
    weakest = min(measured, key=lambda k: measured[k])
    asks = {
        "retrieval_support": (
            "the documents on file do not appear to cover this case at all, so please state "
            "which document or clause governs it, or confirm that none does"
        ),
        "citation_coverage": (
            "the retrieved text is related but does not directly state an answer, so please "
            "confirm the correct answer and which passage supports it"
        ),
        "question_coverage": (
            "the documents touch on this but never mention part of what was asked, so please "
            "answer that part, or say which document covers it"
        ),
        "ensemble_agreement": (
            "the available sources support more than one reading, so please state which "
            "reading is correct and why the other is wrong"
        ),
    }
    return f"""A user asked: "{query}"

Closest material on file: {docs}

Not answered: the evidence was too weak to rely on (composite {confidence.composite:.2f}):
{_evidence_lines(confidence)}

The weakest signal was {weakest.replace("_", " ")}, meaning {asks[weakest]}.

Your answer will be added to the knowledge base, so please make it self-contained."""

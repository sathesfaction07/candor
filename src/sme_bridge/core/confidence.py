import logging

from sme_bridge.models import ConfidenceBreakdown

logger = logging.getLogger(__name__)

# Weights over the evidence components. They are renormalised over whichever
# components are actually available, so a missing component withholds its weight rather
# than contributing a default value.
WEIGHT_RETRIEVAL = 0.35
WEIGHT_ENSEMBLE = 0.30
WEIGHT_CITATION = 0.35
# The heaviest, because it is what tells an answerable question from one that merely shares
# words with the documents: see evals/questions.json and tests/unit/test_evals.py.
WEIGHT_QUESTION = 0.70


def compute_confidence(
    retrieval_support: float,
    citation_coverage: float | None,
    ensemble_agreement: float | None,
    question_coverage: float | None = None,
) -> ConfidenceBreakdown:
    measured = {
        "retrieval_support": (retrieval_support, WEIGHT_RETRIEVAL),
        "citation_coverage": (citation_coverage, WEIGHT_CITATION),
        "ensemble_agreement": (ensemble_agreement, WEIGHT_ENSEMBLE),
        "question_coverage": (question_coverage, WEIGHT_QUESTION),
    }
    components = {k: score for k, (score, _) in measured.items() if score is not None}
    weights = {k: measured[k][1] for k in components}

    total_weight = sum(weights.values())
    composite = sum(components[k] * weights[k] for k in components) / total_weight
    composite = max(0.0, min(1.0, composite))

    return ConfidenceBreakdown(
        retrieval_support=retrieval_support,
        ensemble_agreement=ensemble_agreement,
        citation_coverage=citation_coverage,
        question_coverage=question_coverage,
        composite=composite,
        calibrated=False,
        components={
            "weights_used": {k: weights[k] / total_weight for k in components},
            "components_available": list(components),
        },
    )

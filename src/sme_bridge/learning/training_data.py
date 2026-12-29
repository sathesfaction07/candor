import logging

from sme_bridge.core.ledger import GapLedger
from sme_bridge.learning.outcomes import OutcomeLog
from sme_bridge.models import ConfidenceBreakdown

logger = logging.getLogger(__name__)


def build_training_examples(
    ledger: GapLedger,
    outcomes: OutcomeLog | None = None,
) -> list[tuple[ConfidenceBreakdown, bool]]:
    # Uses the ledger interface rather than reaching for private attributes: sniffing for
    # _cache/gaps silently returned [] for any other implementation, and an empty training
    # set produces a classifier that looks fitted while having learned nothing.
    #
    # "indexed" is simply what an answered gap becomes a moment later. Leaving it out, as this
    # once did, meant that every gap closed in the normal way was lost to training.
    examples = [
        (gap.confidence, False)
        for gap in ledger.list_all()
        if gap.status in ("answered", "indexed") and gap.sme_answer
    ]
    if outcomes:
        examples += [(o.confidence, bool(o.correct)) for o in outcomes.judged()]
    return examples

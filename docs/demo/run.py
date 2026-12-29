"""What the demo in the README shows: one answer, one refusal, and the refusal put right.

The documents, search, evidence scores and gate are real. Candor asks several AI models and
checks whether they agree; those are paid services, so their replies here are written below.
From the repository: python docs/demo/run.py > docs/demo/run.json
"""

import json
from pathlib import Path

from sme_bridge.config import settings
from sme_bridge.core.engine import Engine
from sme_bridge.core.ensemble import EnsembleClient
from sme_bridge.core.gate import ThresholdGate
from sme_bridge.core.ledger import InMemoryLedger
from sme_bridge.ingest import get_reader
from sme_bridge.retrieval import get_retrieval_backend

DATA = Path(__file__).resolve().parents[2] / "data"
KNOWN = "What must battery-operated toys do about battery compartments?"
UNKNOWN = "Which lab do we send toy drones to?"
EXPERT = "Toy drones go to the Pune lab. Book a slot two weeks ahead."

WRITTEN_FOR_THE_DEMO = {
    (KNOWN, False): [
        "Battery compartments must be secure: screw-secured, or needing tools to open.",
        "Battery compartments must be secure, screw-secured or require tools to open.",
    ],
    (UNKNOWN, False): ["Probably Leeds.", "Try the supplier's own laboratory first."],
    (UNKNOWN, True): [
        "Toy drones go to the Pune lab. Book a slot two weeks ahead.",
        "Toy drones go to the Pune lab, so book a slot two weeks ahead.",
    ],
}


def stand_in(model: str, system: str, user: str) -> str:
    question = user.rsplit("Question: ", 1)[1]
    taught = EXPERT in user
    return WRITTEN_FOR_THE_DEMO[question, taught][int(model)]


def show(answer) -> dict:
    c = answer.confidence
    return {
        "answered": answer.answered,
        "text": answer.text,
        "evidence": round(c.composite, 2),
        "agreement": round(c.ensemble_agreement, 2),
        "gate": c.components["gate_reason"],
        "sources": sorted({x.doc_id for x in answer.citations}),
    }


if __name__ == "__main__":
    documents = get_retrieval_backend("keyword")
    chunks = []
    for path in sorted(DATA.glob("*.txt")):
        chunks += get_reader(path).read(path)
    documents.index(chunks)
    gaps = InMemoryLedger()
    candor = Engine(
        documents,
        gaps,
        EnsembleClient(["0", "1"], stand_in),
        ThresholdGate(threshold=settings.evidence_gate),
    )
    out = {"known": show(candor.answer(KNOWN)), "unknown": show(candor.answer(UNKNOWN))}
    gap = gaps.list_open()[0]
    out["recorded_gap"] = {"question": gap.query, "asks_the_expert": gap.sme_question}
    candor.ingest_sme_answer(gap.gap_id, EXPERT)
    out["asked_again"] = show(candor.answer(UNKNOWN))
    out["gaps_still_open"] = len(gaps.list_open())
    print(json.dumps(out, indent=1))

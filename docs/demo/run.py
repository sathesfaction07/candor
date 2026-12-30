"""What the demo in the README shows: the right country's rule, a refusal, and an expert's reply.

It is the program as it comes, without any AI model. The documents in data/ and the expert's
reply are invented. From the repository: python docs/demo/run.py > docs/demo/run.json
"""

import json
from pathlib import Path

from sme_bridge.config import Settings
from sme_bridge.core.engine import Engine
from sme_bridge.core.gate import ThresholdGate
from sme_bridge.core.ledger import InMemoryLedger
from sme_bridge.ingest import get_reader
from sme_bridge.retrieval import get_retrieval_backend

DATA = Path(__file__).resolve().parents[2] / "data"
KNOWN = "How old can a test report be?"
UNSURE = "Merchant sent a Spanish document"
UNKNOWN = "Which lab do we send toy drones to?"
EXPERT = "Toy drones go to the Pune lab. Book a slot two weeks ahead."


def show(answer) -> dict:
    sources = answer.citations or ([answer.closest] if answer.closest else [])
    return {
        "answered": answer.answered,
        "text": answer.text,
        "evidence": round(answer.confidence.composite, 2),
        "gate": answer.confidence.components["gate_reason"],
        "passage": sources[0].quoted_span if sources else None,
        "source": sources[0].section or sources[0].doc_id if sources else None,
    }


if __name__ == "__main__":
    documents = get_retrieval_backend("keyword")
    for region in ("us", "de"):
        for path in sorted((DATA / region).iterdir()):
            chunks = get_reader(path).read(path)
            for chunk in chunks:
                chunk.metadata["region"] = region.upper()
            documents.index(chunks)
    gaps = InMemoryLedger()
    candor = Engine(documents, gaps, gate=ThresholdGate(Settings().evidence_gate))
    out = {
        "known_us": show(candor.answer(KNOWN, region="US")),
        "known_de": show(candor.answer(KNOWN, region="DE")),
        "unsure": show(candor.answer(UNSURE, region="US")),
        "unknown": show(candor.answer(UNKNOWN, region="US")),
    }
    gap = next(g for g in gaps.list_open() if g.query == UNKNOWN)
    candor.ingest_sme_answer(gap.gap_id, EXPERT)
    out["asked_again"] = show(candor.answer(UNKNOWN, region="US"))
    print(json.dumps(out, indent=1, ensure_ascii=False))

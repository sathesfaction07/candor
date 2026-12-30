import hmac
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from flask.typing import ResponseReturnValue
from pydantic import BaseModel, Field, ValidationError

from sme_bridge.assemble import build_engine, pick_region
from sme_bridge.config import settings
from sme_bridge.core.gate import ThresholdGate
from sme_bridge.learning.calibration import (
    CalibrationReport,
    compute_calibration_report,
    load_eval_examples,
)
from sme_bridge.learning.classifier import CalibratedGate
from sme_bridge.learning.outcomes import Outcome, OutcomeLog
from sme_bridge.models import Citation
from sme_bridge.retrieval import SearchUnavailableError

logging.basicConfig(
    level=settings.log_level,
    format='{"time":"%(asctime)s","level":"%(levelname)s","module":"%(module)s","msg":"%(message)s"}',
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("sme_bridge")

app = Flask(__name__)

engine = build_engine(settings)
ledger = engine.ledger
outcomes = OutcomeLog(settings.outcomes_path)
calibration_report: CalibrationReport | None = None

# The index is rebuilt when an expert's answer comes in. A search must not see half of it.
one_at_a_time = threading.Lock()
START_TIME = time.time()
request_count = 0


class QueryRequest(BaseModel):
    query: str = Field(max_length=2000)
    region: str | None = None
    # The question asked just before this one, so that "and how often?" can be understood.
    before: str | None = Field(None, max_length=2000)


class NotHelpfulRequest(BaseModel):
    note: str = Field("", max_length=2000)


class AnswerGapRequest(BaseModel):
    answer: str
    answered_by: str = "sme"


class VerdictRequest(BaseModel):
    correct: bool
    judged_by: str = "user"


def _body() -> dict[str, Any]:
    """The request's JSON object. Anything else becomes a plain 400, not a crash."""
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else {}


def _bad_request(e: ValidationError) -> ResponseReturnValue:
    details = e.errors(include_url=False, include_context=False, include_input=False)
    return jsonify({"error": "Invalid request", "details": details}), 400


def _expert_only() -> ResponseReturnValue | None:
    """What an expert says is served as fact afterwards, so it can be put behind a token."""
    given = request.headers.get("Authorization", "").removeprefix("Bearer ")
    if settings.expert_token and not hmac.compare_digest(
        given.encode(), settings.expert_token.encode()
    ):
        return jsonify({"error": "An expert token is needed for this"}), 401
    return None


@app.get("/health")
def health() -> ResponseReturnValue:
    return jsonify(
        {
            "status": "healthy",
            "uptime_seconds": round(time.time() - START_TIME, 1),
            "requests_served": request_count,
            "retrieval_backend": settings.retrieval_backend,
            "gate_calibrated": isinstance(engine.gate, CalibratedGate),
        }
    )


@app.get("/expert")
def expert_page() -> ResponseReturnValue:
    return send_from_directory(Path(__file__).parent / "pages", "expert.html")


def _regions() -> list[str]:
    return settings.regions or engine.retrieval.regions()


def _source(c: Citation) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "page": c.page,
        "section": c.section,
        "quoted_span": c.quoted_span,
        "from_expert": c.doc_id.startswith("sme_answer_"),
    }


@app.get("/api/regions")
def list_regions() -> ResponseReturnValue:
    return jsonify({"regions": _regions()})


@app.post("/api/query")
def handle_query() -> ResponseReturnValue:
    global request_count
    request_count += 1

    try:
        req = QueryRequest(**_body())
    except ValidationError as e:
        return _bad_request(e)

    if not req.query.strip():
        return jsonify({"error": "Query cannot be empty"}), 400

    logger.info(f"Query: {req.query}")
    try:
        region = pick_region(req.region, _regions())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    try:
        with one_at_a_time:
            answer = engine.answer(
                req.query, top_k=settings.top_k, region=region, before=req.before
            )
    except SearchUnavailableError as e:
        logger.error(str(e))
        return jsonify({"error": "Search is unavailable. This was not recorded as a gap"}), 503

    response = {
        "answered": answer.answered,
        "follow_up": answer.follow_up,
        "region": region,
        "text": answer.text,
        "confidence": {
            "retrieval_support": answer.confidence.retrieval_support,
            "question_coverage": answer.confidence.question_coverage,
            "ensemble_agreement": answer.confidence.ensemble_agreement,
            "citation_coverage": answer.confidence.citation_coverage,
            "composite": answer.confidence.composite,
            "calibrated": answer.confidence.calibrated,
            "components_available": answer.confidence.components.get("components_available", []),
            "gate_reason": answer.confidence.components.get("gate_reason", ""),
        },
        "citations": [_source(c) for c in answer.citations],
    }

    if answer.confidence.calibrated:
        response["confidence"]["calibrated_probability"] = answer.confidence.components.get(
            "calibrated_probability"
        )

    if answer.answered:
        response["answer_id"] = uuid.uuid4().hex[:8]
        outcomes.record(
            Outcome(
                answer_id=response["answer_id"],
                query=req.query,
                text=answer.text,
                confidence=answer.confidence,
                region=region,
            )
        )
    else:
        # The gap this very question made. "The latest open gap" would be someone else's
        # whenever two people ask at once.
        response["gap_id"] = answer.gap_id
        response["sme_question"] = answer.text
        # Not an answer. The person who asked can see whether it helps, and then withdraw the
        # question, which saves the expert the work.
        response["closest"] = _source(answer.closest) if answer.closest else None

    return jsonify(response)


@app.get("/api/gaps")
def list_gaps() -> ResponseReturnValue:
    gaps = ledger.list_open()
    # The one that most people wait for comes first.
    gaps_sorted = sorted(gaps, key=lambda g: (g.asked, g.asked_at), reverse=True)
    return jsonify(
        {
            "gaps": [
                {
                    "gap_id": g.gap_id,
                    "query": g.query,
                    "region": g.region,
                    "asked": g.asked,
                    "asked_at": g.asked_at.isoformat(),
                    "sme_question": g.sme_question,
                    "confidence_composite": g.confidence.composite,
                }
                for g in gaps_sorted
            ],
            "count": len(gaps_sorted),
        }
    )


@app.get("/api/gaps/<gap_id>")
def show_gap(gap_id: str) -> ResponseReturnValue:
    """For the person who asked: has an expert answered yet?"""
    gap = ledger.get(gap_id)
    if not gap:
        return jsonify({"error": f"Gap not found: {gap_id}"}), 404
    return jsonify(
        {"gap_id": gap_id, "query": gap.query, "status": gap.status, "answer": gap.sme_answer}
    )


@app.post("/api/gaps/<gap_id>/withdraw")
def withdraw_gap(gap_id: str) -> ResponseReturnValue:
    """The person who asked has found the answer, so the expert needn't look. Nothing is learnt
    from it: only what an expert says is served as fact."""
    if not ledger.withdraw(gap_id):
        return jsonify({"error": f"No open question with this ID: {gap_id}"}), 404
    return jsonify({"gap_id": gap_id, "status": "withdrawn"})


@app.post("/api/gaps/<gap_id>/answer")
def answer_gap(gap_id: str) -> ResponseReturnValue:
    if refused := _expert_only():
        return refused

    gap = ledger.get(gap_id)
    if not gap:
        return jsonify({"error": f"Gap not found: {gap_id}"}), 404

    if gap.status != "open":
        return jsonify({"error": f"Gap already answered: {gap_id}"}), 400

    try:
        req = AnswerGapRequest(**_body())
    except ValidationError as e:
        return _bad_request(e)

    if not req.answer.strip():
        return jsonify({"error": "Answer cannot be empty"}), 400

    with one_at_a_time:
        engine.ingest_sme_answer(gap_id, req.answer, req.answered_by)
    updated_gap = ledger.get(gap_id)

    logger.info(f"Gap {gap_id}: {updated_gap.status if updated_gap else 'unknown'}")

    return jsonify(
        {
            "gap_id": gap_id,
            "status": updated_gap.status if updated_gap else "unknown",
            "indexed": updated_gap.status == "indexed" if updated_gap else False,
        }
    )


@app.post("/api/answers/<answer_id>/not-helpful")
def answer_did_not_help(answer_id: str) -> ResponseReturnValue:
    """Anyone may say this. It asks an expert, and changes nothing by itself."""
    try:
        req = NotHelpfulRequest(**_body())
    except ValidationError as e:
        return _bad_request(e)
    given = outcomes.get(answer_id)
    if not given:
        return jsonify({"error": f"Answer not found: {answer_id}"}), 404
    gap_id = engine.not_helpful(
        given.query, given.text, given.confidence, req.note.strip(), given.region
    )
    return jsonify({"gap_id": gap_id})


@app.post("/api/answers/<answer_id>/verdict")
def judge_answer(answer_id: str) -> ResponseReturnValue:
    if refused := _expert_only():
        return refused
    try:
        req = VerdictRequest(**_body())
    except ValidationError as e:
        return _bad_request(e)
    if not outcomes.judge(answer_id, req.correct, req.judged_by):
        return jsonify({"error": f"Answer not found: {answer_id}"}), 404
    return jsonify({"answer_id": answer_id, "correct": req.correct})


@app.get("/api/calibration")
def get_calibration() -> ResponseReturnValue:
    if calibration_report is None:
        load_calibration(settings.calibration_path)
    if calibration_report is None:
        return jsonify(
            {
                "calibrated": False,
                "message": (
                    "The gate is UNCALIBRATED. The threshold of "
                    f"{settings.evidence_gate:.2f} operates on a raw evidence composite, "
                    "not a probability. To obtain a calibrated gate where 0.90 means '90% "
                    "likely correct,' judge answers as they are given, then run 'train'. Until "
                    "then, the gate's threshold is a heuristic tuning knob, not a statistical "
                    "guarantee."
                ),
            }
        )

    return jsonify(
        {
            "calibrated": True,
            "ece": calibration_report.ece,
            "brier_score": calibration_report.brier_score,
            "sample_count": calibration_report.sample_count,
            "accuracy_at_gate": calibration_report.accuracy_at_gate,
            "gate_threshold": calibration_report.gate_threshold,
            "bins": calibration_report.bins,
        }
    )


def load_calibration(report_path: str | Path) -> None:
    global calibration_report
    examples = load_eval_examples(str(report_path))
    if examples:
        calibration_report = compute_calibration_report(
            examples, gate_threshold=settings.evidence_gate
        )
        logger.info(f"Loaded calibration report: {len(examples)} examples")


def set_gate(new_gate: ThresholdGate | CalibratedGate) -> None:
    engine.gate = new_gate
    logger.info(f"Gate updated: {type(new_gate).__name__}")

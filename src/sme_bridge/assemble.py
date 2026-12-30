"""Puts an engine together from the settings. The command line and the API both start here."""

from pathlib import Path

from sme_bridge.config import Settings
from sme_bridge.core.engine import Engine
from sme_bridge.core.ensemble import EnsembleClient
from sme_bridge.core.gate import Gate, ThresholdGate
from sme_bridge.core.ledger import GapLedger, get_ledger
from sme_bridge.learning.classifier import AbstentionClassifier, CalibratedGate
from sme_bridge.retrieval import open_backend


def build_gate(settings: Settings) -> Gate:
    if Path(settings.classifier_path).exists():
        classifier = AbstentionClassifier.load(settings.classifier_path)
        return CalibratedGate(classifier, threshold=settings.confidence_gate)
    return ThresholdGate(threshold=settings.evidence_gate)


def build_engine(
    settings: Settings, backend: str | None = None, ledger: GapLedger | None = None
) -> Engine:
    ensemble = None
    if settings.ensemble:
        from sme_bridge.core.bedrock import bedrock_invoker

        ensemble = EnsembleClient(
            settings.ensemble_models, bedrock_invoker(settings.bedrock_region)
        )
    return Engine(
        retrieval=open_backend(settings, backend),
        ledger=ledger or get_ledger(settings.ledger_backend, **_ledger_options(settings)),
        ensemble=ensemble,
        gate=build_gate(settings),
    )


def pick_region(asked: str | None, known: list[str]) -> str | None:
    """Whose rules a question is about. Never a guess: another country's rule is a wrong answer."""
    region = (asked or "").strip().upper() or None
    if region in known or (region is None and not known):
        return region
    there = f"There is: {', '.join(known)}." if known else "The documents have no regions."
    if region is None:
        raise ValueError(f"Say for which region you ask. {there}")
    raise ValueError(f"There are no documents for {region}. {there}")


def _ledger_options(settings: Settings) -> dict:
    return {"path": settings.ledger_path} if settings.ledger_backend == "jsonl" else {}

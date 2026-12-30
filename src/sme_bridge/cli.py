import json
import logging
import uuid
from pathlib import Path

import click

from sme_bridge.assemble import build_engine, pick_region
from sme_bridge.config import Settings
from sme_bridge.core.ledger import get_ledger
from sme_bridge.ingest import READERS, get_reader
from sme_bridge.learning.calibration import (
    compute_calibration_report,
    load_eval_examples,
)
from sme_bridge.learning.classifier import AbstentionClassifier
from sme_bridge.learning.outcomes import Outcome, OutcomeLog
from sme_bridge.learning.training_data import build_training_examples
from sme_bridge.retrieval import SearchUnavailableError, open_backend

logging.basicConfig(
    level="INFO",
    format='{"time":"%(asctime)s","level":"%(levelname)s","module":"%(module)s","msg":"%(message)s"}',
    datefmt="%Y-%m-%dT%H:%M:%S",
)


def _ledger():
    # Settings are re-read per invocation: a module-level singleton would freeze SB_* env
    # vars at import time, so documented overrides would silently do nothing.
    s = Settings()
    return get_ledger(s.ledger_backend, path=s.ledger_path)


@click.group()
def cli() -> None:
    pass


@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--backend", default=None, help="Retrieval backend (default: SB_RETRIEVAL_BACKEND)")
@click.option("--region", default=None, help="These documents count in this region only, e.g. US")
def ingest(path: str, backend: str | None, region: str | None) -> None:
    doc_path = Path(path)
    files = [doc_path]
    if doc_path.is_dir():
        files = sorted(p for p in doc_path.iterdir() if p.is_file())
    # One picture or spreadsheet in a folder should not stop the documents beside it.
    readable = [f for f in files if f.suffix.lower() in READERS]
    if doc_path.is_file() and not readable:
        raise click.ClickException(
            f"Cannot read {doc_path.name}. Supported: {', '.join(sorted(READERS))}"
        )
    for skipped in sorted(set(files) - set(readable)):
        click.secho(f"Skipped {skipped.name}: not a supported type", fg="yellow")

    chunks = [chunk for f in readable for chunk in get_reader(f).read(f)]
    for chunk in chunks if region else []:
        chunk.metadata["region"] = region.strip().upper()
    count = open_backend(Settings(), backend).index(chunks)
    if chunks and not count:
        raise click.ClickException("This backend cannot be filled from here. Sync its own source")
    where = f"{len(readable)} files" if doc_path.is_dir() else doc_path.name
    click.echo(f"Indexed {count} chunks from {where}")


@cli.command()
@click.argument("query")
@click.option("--backend", default=None, help="Retrieval backend (default: SB_RETRIEVAL_BACKEND)")
@click.option("--top-k", default=5, help="Number of results to retrieve")
@click.option("--region", default=None, help="Whose rules, if there are several")
@click.option("--before", default=None, help="The question before this one, for a follow-up")
def ask(
    query: str, backend: str | None, top_k: int, region: str | None, before: str | None
) -> None:
    settings = Settings()
    try:
        engine = build_engine(settings, backend)
        try:
            region = pick_region(region, settings.regions or engine.retrieval.regions())
        except ValueError as e:
            raise click.ClickException(f"{e} Use --region") from None
        answer = engine.answer(query, top_k=top_k, region=region, before=before)
    except SearchUnavailableError as e:
        raise click.ClickException(str(e)) from e

    click.secho("\n=== Confidence Breakdown ===", fg="blue", bold=True)
    for label, score in (
        ("Retrieval support", answer.confidence.retrieval_support),
        ("Question coverage", answer.confidence.question_coverage),
        ("Ensemble agreement", answer.confidence.ensemble_agreement),
        ("Citation coverage", answer.confidence.citation_coverage),
    ):
        click.echo(f"{label + ':':<21}" + ("not measured" if score is None else f"{score:.2f}"))
    click.echo(f"Composite:           {answer.confidence.composite:.2f}")
    click.echo(f"Calibrated:          {answer.confidence.calibrated}")
    click.echo(f"Gate reason:         {answer.confidence.components.get('gate_reason', 'N/A')}")

    if answer.answered:
        click.secho("\n=== Answer ===", fg="green", bold=True)
        click.echo(answer.text)
        if answer.citations:
            click.secho("\n=== Citations ===", fg="cyan")
            for i, cit in enumerate(answer.citations, 1):
                page_str = f", page {cit.page}" if cit.page else ""
                click.echo(f'{i}. [{cit.doc_id}{page_str}] "{cit.quoted_span}"')
        answer_id = uuid.uuid4().hex[:8]
        OutcomeLog(settings.outcomes_path).record(
            Outcome(
                answer_id=answer_id,
                query=query,
                text=answer.text,
                confidence=answer.confidence,
                region=region,
            )
        )
        click.echo(f"\nWas this right? candor feedback {answer_id} right|wrong")
    else:
        click.secho("\n=== ABSTAINED ===", fg="yellow", bold=True)
        click.echo("The system lacks confidence to answer. Generated SME question:\n")
        click.echo(answer.text)
        if answer.closest:
            click.secho("\n=== Closest passage (not an answer) ===", fg="cyan")
            where = answer.closest.section or answer.closest.doc_id
            click.echo(f'[{where}] "{answer.closest.quoted_span}"')
        click.echo(f"\nGap ID: {answer.gap_id}")


@cli.command()
@click.option("--port", default=8000, show_default=True)
def serve(port: int) -> None:
    """Starts the service for the browser window, and a page for the expert."""
    from sme_bridge.app import app

    # Only this computer, and only under its own name: a website can't pose as this service.
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    click.echo(f"The expert's page: http://127.0.0.1:{port}/expert   Stop with Ctrl+C")
    app.run(host="127.0.0.1", port=port, threaded=True)


@cli.command()
@click.argument("answer_id")
@click.argument("verdict", type=click.Choice(["right", "wrong"]))
@click.option("--by", default="user", help="Who is saying so")
def feedback(answer_id: str, verdict: str, by: str) -> None:
    """Says whether an answer was right. This is what `train` learns from."""
    if not OutcomeLog(Settings().outcomes_path).judge(answer_id, verdict == "right", by):
        raise click.ClickException(f"No answer with ID {answer_id}")
    click.echo(f"Recorded: {answer_id} was {verdict}")


@cli.command()
def gaps() -> None:
    ledger = _ledger()
    open_gaps = ledger.list_open()

    if not open_gaps:
        click.echo("No open knowledge gaps")
        return

    click.secho(f"\n=== Open Knowledge Gaps ({len(open_gaps)}) ===\n", fg="yellow", bold=True)
    for gap in sorted(open_gaps, key=lambda g: g.asked_at, reverse=True):
        click.secho(f"Gap ID: {gap.gap_id}", fg="cyan")
        click.echo(f"Query:  {gap.query}")
        click.echo(f"Asked:  {gap.asked_at.isoformat()}")
        click.echo(f"Confidence: {gap.confidence.composite:.2f}")
        click.echo(f"Question for SME:\n{gap.sme_question}")
        click.echo("")


@cli.command()
@click.argument("gap_id")
@click.argument("sme_answer")
@click.option("--backend", default=None, help="Retrieval backend (default: SB_RETRIEVAL_BACKEND)")
@click.option("--answered-by", default="sme", help="Who answered this gap")
def answer(gap_id: str, sme_answer: str, backend: str | None, answered_by: str) -> None:
    ledger = _ledger()
    gap = ledger.get(gap_id)
    if not gap:
        raise click.ClickException(f"Gap not found: {gap_id}")
    if gap.status != "open":
        raise click.ClickException(f"Gap already answered: {gap_id}")
    if not sme_answer.strip():
        raise click.ClickException("The answer is empty")

    build_engine(Settings(), backend, ledger).ingest_sme_answer(gap_id, sme_answer, answered_by)
    updated = ledger.get(gap_id)
    if updated and updated.status == "indexed":
        click.secho(f"\n✓ Gap {gap_id} answered and indexed", fg="green", bold=True)
    else:
        click.secho(
            f"\nGap {gap_id} answered, but this backend cannot be added to from here. "
            "Put the answer in its own source and sync it",
            fg="yellow",
        )


@cli.command()
@click.argument("eval_path", type=click.Path(exists=True))
@click.option("--output", default="calibration_report.json", help="Output report path")
@click.option("--n-bins", default=10, help="Number of calibration bins")
def calibrate(eval_path: str, output: str, n_bins: int) -> None:
    examples = load_eval_examples(eval_path)
    if not examples:
        raise click.ClickException("No evaluation examples found")

    report = compute_calibration_report(
        examples, n_bins=n_bins, gate_threshold=Settings().evidence_gate
    )

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report.model_dump(mode="json"), f, indent=2)

    click.secho("\n=== Calibration Report ===", fg="blue", bold=True)
    click.echo(f"Samples:             {report.sample_count}")
    click.echo(f"ECE:                 {report.ece:.4f}")
    click.echo(f"Brier score:         {report.brier_score:.4f}")
    if report.accuracy_at_gate is not None:
        click.echo(f"Gate threshold:      {report.gate_threshold:.2f}")
        click.echo(f"Accuracy at gate:    {report.accuracy_at_gate:.2%}")
        delta = abs(report.accuracy_at_gate - report.gate_threshold)
        if delta < 0.05:
            quality = "well-calibrated"
            color = "green"
        elif report.accuracy_at_gate > report.gate_threshold:
            quality = f"under-confident (actual {delta:.2%} higher)"
            color = "yellow"
        else:
            quality = f"over-confident (actual {delta:.2%} lower)"
            color = "red"
        click.secho(f"Assessment:          {quality}", fg=color)

    click.echo(f"\nReport saved to {output}")


@cli.command()
@click.option("--output", default=None, help="Where to save it (default: SB_CLASSIFIER_PATH)")
def train(output: str | None) -> None:
    """Learns from answers people judged, and from questions that had to go to an expert."""
    settings = Settings()
    examples = build_training_examples(_ledger(), OutcomeLog(settings.outcomes_path))
    if not examples:
        raise click.ClickException("Nothing to learn from yet: no judged answers or closed gaps")

    classifier = AbstentionClassifier()
    try:
        classifier.fit(examples)
    except ValueError as e:
        raise click.ClickException(str(e)) from e

    path = output or settings.classifier_path
    classifier.save(path)
    click.secho(f"\n✓ Trained classifier on {len(examples)} examples", fg="green", bold=True)
    click.echo(f"Saved to {path}")


if __name__ == "__main__":
    cli()

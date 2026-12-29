import tempfile
from datetime import datetime
from pathlib import Path

from click.testing import CliRunner

from sme_bridge.cli import cli
from sme_bridge.core.ledger import JSONLLedger
from sme_bridge.models import ConfidenceBreakdown, KnowledgeGap


def test_ingest_single_file():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        doc_path = Path(tmpdir) / "test.txt"
        doc_path.write_text("Battery compartments must be secured with screws.")

        result = runner.invoke(cli, ["ingest", str(doc_path)])
        assert result.exit_code == 0
        assert "Indexed" in result.output
        assert "chunks" in result.output


DATA = str(Path(__file__).resolve().parents[2] / "data")
KNOWN = "What must battery toys do about battery compartments?"
UNKNOWN = "Which lab do we send toy drones to?"


def run(*args, ok=True):
    result = CliRunner().invoke(cli, list(args))
    assert (result.exit_code == 0) is ok, result.output
    return result.output


def after(label, output):
    return output.split(label, 1)[1].split()[0]


def test_what_one_command_ingests_the_next_can_answer_from():
    run("ingest", DATA)
    shown = run("ask", KNOWN)
    assert "=== Answer ===" in shown
    assert "require tools to open" in shown
    assert "toy-safety-addendum.txt" in shown


def test_the_whole_loop_from_the_command_line():
    run("ingest", DATA)
    refused = run("ask", UNKNOWN)
    assert "ABSTAINED" in refused
    run("answer", after("Gap ID:", refused), "Toy drones go to the Pune lab.")
    assert "Pune" in run("ask", UNKNOWN)
    # The expert's answer is added to the documents. It once replaced them all.
    assert "require tools to open" in run("ask", KNOWN)


def test_judged_answers_train_a_gate_that_is_then_used():
    run("ingest", DATA)
    for question in (KNOWN, "At what temperature must thermal fuses activate?"):
        run("feedback", after("candor feedback", run("ask", question)), "right")
    for question in (UNKNOWN, "Who approves refunds for recalled cribs?"):
        run("answer", after("Gap ID:", run("ask", question)), "Ask the safety desk.")
    assert "4 examples" in run("train")
    assert "Calibrated probability" in run("ask", KNOWN)


def test_a_file_it_cannot_read_does_not_stop_the_folder(tmp_path):
    (tmp_path / "rules.txt").write_text("Battery compartments must be secured with screws.")
    (tmp_path / "photo.png").write_bytes(b"")
    shown = run("ingest", str(tmp_path))
    assert "Skipped photo.png" in shown
    assert "from 1 files" in shown


def test_mistakes_are_reported_as_failures():
    assert "Gap not found" in run("answer", "nope", "text", ok=False)
    assert "No answer with ID" in run("feedback", "nope", "right", ok=False)
    assert "Nothing to learn from" in run("train", ok=False)


def test_gaps_command_with_no_gaps():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        ledger_path = Path(tmpdir) / "gaps.jsonl"
        result = runner.invoke(cli, ["gaps"], env={"SB_LEDGER_PATH": str(ledger_path)})
        assert result.exit_code == 0
        assert "No open knowledge gaps" in result.output


def test_calibrate_command():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        eval_path = Path(tmpdir) / "eval.jsonl"
        eval_path.write_text(
            '{"query": "test", "prediction_confidence": 0.9, "is_correct": true}\n'
            '{"query": "test2", "prediction_confidence": 0.8, "is_correct": true}\n'
        )
        output_path = Path(tmpdir) / "report.json"

        result = runner.invoke(cli, ["calibrate", str(eval_path), "--output", str(output_path)])
        assert result.exit_code == 0
        assert "Calibration Report" in result.output
        assert "Samples:" in result.output
        assert "ECE:" in result.output
        assert output_path.exists()


def test_train_command():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        ledger_path = Path(tmpdir) / "gaps.jsonl"
        ledger = JSONLLedger(str(ledger_path))
        for n in range(4):
            score = 0.2 + 0.2 * n
            ledger.record(
                KnowledgeGap(
                    gap_id=f"gap-{n}",
                    query=f"question {n}",
                    asked_at=datetime.now(),
                    confidence=ConfidenceBreakdown(
                        retrieval_support=score,
                        ensemble_agreement=None,
                        citation_coverage=score,
                        composite=score,
                    ),
                    sme_question=f"please clarify {n}",
                    retrieved_chunk_ids=[],
                    status="open",
                )
            )
            ledger.mark_answered(f"gap-{n}", f"answer {n}", "expert")
        output_path = Path(tmpdir) / "classifier.joblib"

        result = runner.invoke(
            cli,
            ["train", "--output", str(output_path)],
            env={"SB_LEDGER_PATH": str(ledger_path)},
        )
        # Gap-derived training data is all negatives by construction, so this must fail
        # loudly rather than produce a classifier that has learned nothing.
        assert result.exit_code != 0
        assert "both classes" in result.output
        assert not output_path.exists()


def test_ask_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["ask", "--help"])
    assert result.exit_code == 0
    assert "query" in result.output.lower()

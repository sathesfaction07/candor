# Candor

An AI subject-matter-expert assistant over SOP documents with calibrated confidence gating.

**Engagement readout:** [ENGAGEMENT.md](ENGAGEMENT.md) describes how this would be scoped, proven and rolled out for a customer, including what is not yet measured.

## What It Does

Candor answers questions from procedural and policy documents. The defining feature is that **it knows what it does not know**: when the evidence is too weak to support an answer, the system refuses to respond and instead emits a precise question to ask a human expert. That question, along with the confidence breakdown and retrieved context, is recorded as a knowledge gap. When the expert provides an answer, it is folded back into the system so the same question succeeds the next time.

This is not a safety disclaimer layered over an answering system. Abstention is the architecture. Every answer carries a `ConfidenceBreakdown` with up to four measured evidence scores (retrieval support, question coverage, citation coverage, ensemble agreement), a composite, and an auditability dict. A gate compares the composite against a threshold and decides whether to answer or abstain. The threshold and the composite are both inspectable and tunable.

## See it work

A question the documents answer, one they don't, and the same one after an expert has helped.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/demo/demo-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-wide.svg">
  <img src="docs/demo/demo-light-wide.svg" width="860" alt="Candor demo: an assistant that says “I don’t know” instead of guessing. The same scenes are written out below.">
</picture>

<details>
<summary>Read the demo as text</summary>

**1. The answer is there.** Someone asks: What must battery toys do about battery compartments?

- *In the documents:* “Battery compartments must be secure (screw-secured or require tools to open…)”.
- *With Candor:* Asks two AIs. They agree. Finds the words in the documents. “Battery compartments must be secure: screw-secured, or needing tools to open.” **✓ Answered, with its source.**

**2. The answer isn’t there.** Someone asks: Which lab do we send toy drones to?

- *In the documents:* Nothing about which lab.
- *With Candor:* Asks two AIs. Each guesses differently. “Not answered: the evidence was too weak to rely on”. **✓ Writes a question for an expert instead.**

**3. The expert replies, once.** Someone asks again: Which lab do we send toy drones to?

- *In the documents:* The expert’s reply is now on file.
- *With Candor:* “Toy drones go to the Pune lab. Book a slot two weeks ahead.” **✓ Nobody has to ask the expert twice.**

It would rather ask than guess. The documents, the scoring and the refusal are real. The AIs’ replies and the expert’s were written for this demo.

The documents, search, scores and refusal are the real program: [run it yourself](docs/demo/run.py). The AIs are paid services, so their replies were written for the demo, and so was the expert's. It also works with no AI at all, quoting the documents directly: on 16 questions kept back from tuning, it refused all 8 that the documents don't answer, and answered 7 of the 8 they do.

</details>

## What This Demonstrates

Four engineering positions, each enforced by a test rather than asserted in prose:

**Confidence is measured, never asserted.** Every number in the response traces to evidence:
the best retrieved chunk's similarity, how much of the question that text covers, how much of the
answer it supports, and how far several models agreed. Weights are named constants, renormalised over whichever signals were
actually available, and the whole breakdown is returned to the caller so a reviewer can see
*which* signal was weak rather than being handed a single opaque score.

**"Not measured" is distinct from "measured zero".** When fewer than two models answer,
agreement is `None`, not `0.0` -- because zero would claim the models *disagreed*, which is a far
stronger statement than "we do not know". A test asserts that unmeasured agreement scores
strictly higher than measured disagreement. Modelling this properly also surfaced two latent
crashes that the previous zero-default had been quietly masking.

**An evidence score and a probability are different things.** They get separate thresholds, and
the probabilistic one stays inert until it has been earned. A 0.90 threshold applied to a raw
similarity scale would look strict while abstaining on essentially everything -- the end-to-end
test demonstrates exactly that failure so it cannot creep back in.

**The loop actually closes.** Abstain, generate a specific question for a human expert, record
the gap, accept the answer, re-index it, and answer the same question next time. That path is
covered end to end by a test, not described in a diagram.

## Quickstart

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

Optional vector search (ChromaDB):
```bash
pip install -e ".[vector]"
```

Ingest the sample documents, or a file or folder of your own (PDF, text or markdown):
```bash
python -m sme_bridge.cli ingest data
```

Ask a question the documents answer:
```bash
python -m sme_bridge.cli ask "How must battery compartments be secured?"
```

What you ingest is saved in `knowledge_index.json`, so the next command can search it.

## The loop, from the command line

The sample documents say nothing about where drones are tested. This is real output, shortened:

```
$ python -m sme_bridge.cli ask "Which lab do we send toy drones to?"
Composite:           0.18
Gate reason:         Confidence below threshold (0.18 < 0.60)
=== ABSTAINED ===
Not answered: the evidence was too weak to rely on
Gap ID: 884256c9-4bca-46a9-8ede-bf791360f613

$ python -m sme_bridge.cli answer 884256c9-4bca-46a9-8ede-bf791360f613 \
    "Toy drones go to the Pune lab. Book a slot two weeks ahead."
✓ Gap 884256c9-4bca-46a9-8ede-bf791360f613 answered and indexed

$ python -m sme_bridge.cli ask "Which lab do we send toy drones to?"
Composite:           0.92
=== Answer ===
Toy drones go to the Pune lab. Book a slot two weeks ahead.
Was this right? candor feedback d6694f42 right|wrong
```

`feedback` records whether an answer was right. Once there are right and wrong examples, `train`
turns them into a gate that works in real probabilities, and it is used from then on.

## Does it know when to stay quiet?

`evals/questions.json` holds 32 questions about the sample documents, half with an answer and
half without. Sixteen were used to choose the weights. The other sixteen were kept back.

| | Answered correctly | Refused correctly |
|---|---|---|
| Used to choose the weights | 7 of 8 | 8 of 8 |
| Kept back | 7 of 8 | 8 of 8 |

This is without any AI model, on two short documents, so it is a check on the method and not a
promise about yours. The two misses were one answer quoting the wrong passage and one question it
could have answered but sent to an expert. `pytest tests/unit/test_evals.py` repeats it.

## Architecture

Three retrieval backends behind one interface:
- **Keyword** (local, TF-IDF, zero cloud, zero optional deps): works immediately
- **ChromaDB** (local vector search): optional `[vector]` extra, lazy imports
- **Bedrock Knowledge Base** (AWS): boto3, managed vector store

Document ingestion handles PDF (PyMuPDF, page preservation), text, and markdown. Chunking is sentence-aware with overlap.

Confidence is a renormalised weighted mean of the evidence that could be measured:
- **retrieval support**: how similar the question is to the best passage
- **question coverage**: how much of what was asked about appears in that passage, rare words counting most
- **citation coverage**: how many of the answer's sentences the passages support, numbers included. Measured only when a model writes the answer
- **ensemble agreement**: how similar two models' answers are. Measured only when two models answer

The composite is **not a probability** until calibrated. Two gates exist: `ThresholdGate` (raw composite, uncalibrated) and `CalibratedGate` (fitted logistic regression over the same evidence).

By default no AI model is used: the answer is the passage that fits the question best, copied from the document. Set `SB_ENSEMBLE=true` to have two models on Amazon Bedrock write it instead, which Amazon charges for.

Knowledge gaps are recorded in a JSONL ledger (extensible to other backends). Every refused answer becomes a structured gap record. When the SME responds, the answer is marked indexed and folded into the retrieval corpus.

See `ARCHITECTURE.md` for the full data flow.

## Configuration

Environment variables (prefix: `SB_`):
- `SB_RETRIEVAL_BACKEND`: `keyword` (default), `chromadb`, `bedrock_kb`
- `SB_CONFIDENCE_GATE`: calibrated probability threshold (default: 0.90)
- `SB_EVIDENCE_GATE`: raw composite threshold (default: 0.60)
- `SB_TOP_K`: retrieval result count (default: 5)
- `SB_ENSEMBLE`: ask two Bedrock models and compare them (default: false)
- `SB_ENSEMBLE_MODELS_STR`: comma-separated model IDs for that (default: two Claude models)
- `SB_BEDROCK_KB_ID`, `SB_BEDROCK_REGION`: which Bedrock knowledge base to search
- `SB_INDEX_PATH`, `SB_LEDGER_PATH`, `SB_OUTCOMES_PATH`, `SB_CLASSIFIER_PATH`: where the search index, gaps, judged answers and trained gate are kept
- `SB_EXPERT_TOKEN`: when set, the API accepts experts' answers and verdicts only with this token. Set it anywhere other people can reach, because what an expert says is served as fact

Two thresholds exist because the raw composite is not a probability. `evidence_gate` is used by `ThresholdGate` (uncalibrated, ships active). `confidence_gate` is used by `CalibratedGate` (fitted probability, available after calibration). See ADR 004.

## Testing

```bash
pytest
```

Tests run with no cloud credentials and no optional dependencies. All mocking is done via standard library or pytest fixtures.

## Known Boundaries

Three things about this system are worth stating precisely, because each one is a position
taken deliberately rather than a corner left unfinished. Two of them are findings that most
implementations of this idea never surface at all.

### The gate is uncalibrated, and says so

`ThresholdGate` compares the raw evidence composite against `evidence_gate` (0.60). That number
is a measure of how much supporting evidence was found. It is **not** a probability, and the
system does not pretend otherwise: `confidence_gate` (0.90) stays deliberately inert until a
calibrator has been fitted, at which point `CalibratedGate` sets `calibrated=True` on the
breakdown and the 0.90 starts to mean "roughly nine in ten of the answers this allows are
correct".

This is the opposite of a missing feature. Claiming a percentage you have not measured is the
single most common failure in assistants of this kind -- a prior internal implementation of the
same idea computed confidence by starting at a hardcoded 0.85 and adding small bonuses for
response length and for bullet and bold formatting characters, which measures whether a response
*looks tidy*, not whether it is *right*. Everything needed to earn the 0.90 is built and tested
here: reliability bins, Expected Calibration Error, Brier score, and implied accuracy at the
gate. What it waits on is labelled outcomes, which only real use can produce.

### Refusals alone cannot train it

Every knowledge gap is a case the system declined, so a ledger of gaps holds **negatives only**,
and logistic regression cannot fit a single class. `AbstentionClassifier.fit()` raises an error
naming the cause rather than producing a silently useless model.

The other half comes from people: every answer has an ID, and `candor feedback` or
`POST /api/answers/<id>/verdict` records whether it was right. `train` uses both.

### Some evidence only exists when a model writes the answer

An answer copied out of a document is supported by that document by definition, so citation
coverage would always be 1.0 and mean nothing. It is therefore reported as not measured, and what
decides is whether the passage covers the question. When a model writes the answer, citation
coverage becomes a real check for invented statements.

### What it still cannot do

- Matching is by words, so a question phrased in entirely different words from the document may
  be refused. The ChromaDB option searches by meaning, but has not been measured on the questions
  above.
- Neither the Bedrock models nor the Bedrock knowledge base has been run against the paid
  service. Both are tested with stand-ins.
- Scanned PDFs have no text in them. They are reported, not read.
- Bedrock knowledge bases cannot be added to from here, so an expert's answer has to be put in
  the source they sync from. The command says so.

### Status at a glance

| Capability | State |
|---|---|
| Ingest (PDF with page numbers, text, markdown) | built, tested |
| Retrieval: local keyword | built, tested |
| Retrieval: Bedrock KB, and Bedrock answering models | built, tested against mocked AWS |
| Retrieval: ChromaDB | built, optional, not covered by the tests |
| Abstention with an auditable evidence breakdown | built, tested |
| Expert-question generation, with deterministic fallback | built, tested |
| Knowledge-gap ledger, in-memory and JSONL | built, tested |
| Loop closure: abstain to expert answer to answered | built, proven by an end-to-end test |
| Calibration machinery (ECE, Brier, accuracy at gate) | built, tested; awaiting labelled outcomes |
| Answers judged right or wrong, and training from them | built, tested |
| Abstention classifier and `CalibratedGate` | built, tested; refuses to fit on one class |
| SageMaker fine-tune and calibration jobs | built, tested against mocked AWS |

## Learning Pipeline

Once training data exists:
- `learning/calibration.py`: compute ECE, Brier score, and implied accuracy at the gate
- `learning/classifier.py`: fit logistic regression over evidence features to produce calibrated probabilities
- `learning/sagemaker/finetune.py`: export training data to S3, submit SageMaker fine-tune job, version and roll back models
- `learning/sagemaker/calibration_job.py`: train the abstention classifier as a SageMaker job

Fine-tuning targets form and phrasing. Retrieval carries factual recall. See ADR 005.

## ADRs

Decision records in `docs/adr/`:
- 001: Multi-provider retrieval strategy
- 002: Confidence breakdown auditability
- 003: Confidence as measurable evidence, not LLM self-report
- 004: Raw composite is not a probability; gate must be calibrated
- 005: Retrieval carries factual recall; fine-tuning targets form and phrasing
- 006: "Not measured" is modelled as `None`, not 0.0
- 007: Whether the question is covered decides, more than similarity

## License

MIT

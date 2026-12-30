# Architecture

Candor is a question-answering system that knows when to refuse. The defining flow is: ask a question, get either a grounded answer or a precise question to ask a human expert, fold the expert's answer back in, and answer that question successfully the next time.

## Data Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│ INGESTION                                                           │
│  documents → chunking → index, each piece with its region           │
│  (PDF/text/markdown with page preservation, sentence-aware overlap) │
└────────────────────┬────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│ QUERY                                                               │
│  question, region, question before it → retrieval → top_k          │
└────────────────────┬────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│ ENSEMBLE (if configured)                                            │
│  multiple models answer → agreement measured via TF-IDF cosine      │
└────────────────────┬────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│ CITATION EXTRACTION                                                 │
│  answer text → sentence splitting → span matching → coverage score │
└────────────────────┬────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│ CONFIDENCE SCORING                                                  │
│  retrieval_support + question_coverage + citation_coverage          │
│  + ensemble_agreement, whichever were measured                      │
│  → weighted composite (not a probability)                           │
└────────────────────┬────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│ GATE DECISION                                                       │
│  ThresholdGate: raw composite ≥ evidence_gate (0.55) → answer      │
│  CalibratedGate: calibrated probability ≥ confidence_gate (0.90)   │
│  → answer | abstain                                                 │
└────────────────────┬────────────────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
    ┌─────────┐           ┌─────────────┐
    │ ANSWER  │           │ ABSTAIN     │
    │ return  │           │ (low conf)  │
    └─────────┘           └──────┬──────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │ QUESTION GENERATION        │
                    │ "What is X?" → precise Q   │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │ KNOWLEDGE GAP LEDGER       │
                    │ record gap (query, Q, etc) │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │ SME ANSWERS (external)     │
                    │ human provides answer      │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │ INGEST SME ANSWER          │
                    │ engine.ingest_sme_answer() │
                    │ → mark indexed, reindex    │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │ RETRAIN (if data available)│
                    │ calibrate gate classifier  │
                    └────────────────────────────┘
```

## Module Ownership

### Ingestion (`ingest/`)
- `chunking.py`: splits documents at their headings, then into overlapping sentence-aware chunks. Each chunk keeps its headings, and two rules never share one
- `pdf.py`: extracts text from PDF with page number preservation (PyMuPDF)
- `text.py`: loads plain text and markdown

**Shape**: Documents become `Chunk` objects with `chunk_id`, `doc_id`, `text`, optional `page`, and metadata.

### Retrieval (`retrieval/`)
Three backends behind a single `RetrievalBackend` ABC:
- `keyword.py`: local TF-IDF with scikit-learn, no cloud, kept in a JSON file
- `chromadb_backend.py`: local vector search, lazy imports, optional `[vector]` extra
- `bedrock_kb.py`: AWS-managed vector store via boto3

**Shape**: Query string → list of `RetrievedChunk(chunk, score)` ranked by relevance.

### Core Reasoning (`core/`)
- `engine.py`: top-level `Engine.answer()` orchestrates the flow
- `ensemble.py`: queries multiple models, measures agreement via TF-IDF cosine between their answers
- `citations.py`: finds which sentences in the answer are supported by retrieved text, returns `Citation` list and coverage score
- `confidence.py`: computes `ConfidenceBreakdown.composite` as a renormalised weighted mean over the signals that were measured (question coverage weighs most, see ADR 007)
- `gate.py`: `ThresholdGate` (raw composite) and `CalibratedGate` (fitted probability) decide whether to answer
- `question.py`: generates a precise question for the SME when abstaining
- `ledger.py`: keeps the open questions. The same question is kept once, with how often it was asked. It writes `KnowledgeGap` records to JSONL (or an extensible backend)
- `bedrock.py`: asks one Bedrock model one question; used only when `SB_ENSEMBLE` is on
- `prompts.py`: system and user prompts for the LLM calls

**Key types**:
- `ConfidenceBreakdown`: up to four evidence scores (retrieval support, question coverage, citation coverage, ensemble agreement), a composite, and a `components` dict for auditability. `ensemble_agreement` is `None` when unmeasured (fewer than two models), never 0.0. `citation_coverage` is `None` when the answer was copied from a document.
- `Answer`: text, confidence breakdown, citations, `answered` bool, model versions.
- `KnowledgeGap`: query, confidence, generated SME question, region, how many people wait for it, status (open/answered/indexed/withdrawn), SME answer once provided.

### Learning (`learning/`)
- `calibration.py`: computes ECE, Brier score, and implied accuracy at the gate from evaluation examples
- `classifier.py`: `AbstentionClassifier` fits logistic regression over evidence features to predict correctness probability; `CalibratedGate` wraps it
- `outcomes.py`: remembers answers that were given and whether people said they were right
- `training_data.py`: turns refused questions and judged answers into training examples
- `sagemaker/finetune.py`: exports datasets to S3, submits SageMaker fine-tune jobs, polls status, versions models with rollback
- `sagemaker/calibration_job.py`: trains the abstention classifier as a SageMaker job, registers the artefact

**Critical constraint**: the ledger records only negatives (every gap is a refused answer), so the classifier cannot be fitted until people have also judged some answers (`outcomes.py`). The shipped gate is therefore uncalibrated.

### Configuration (`config.py`)
Two thresholds with distinct meanings:
- `evidence_gate` (0.55): threshold for the **raw composite** used by `ThresholdGate`. This is not a probability. Retrieval support is a TF-IDF cosine around 0.3-0.5 even for strong matches, so a 0.90 threshold here would abstain on everything.
- `confidence_gate` (0.90): threshold for the **calibrated probability** produced by `CalibratedGate`. This can honestly mean "90% of allowed answers are correct" after calibration.

### Application Layer
- `assemble.py`: builds an engine from the settings; the CLI and the API both use it
- `app.py`: Flask server for queries, expert answers and verdicts, used by the browser extension. `candor serve` starts it, on this computer only and under its own name only, so a website can't pose as it
- `pages/expert.html`: where the expert answers
- `cli.py`: command-line interface for ingestion, queries, SME answers, feedback on answers, calibration and training

### Browser extension (`extension/`)
- `src/background/service-worker.js`: the only part that talks to the service. It keeps answers for 15 minutes per region, for when the service is off, and the person's own open questions until they have seen the reply
- `src/popup/`: the window. What the service sends is shown as text, never run as code

## Regions, follow-ups and refusals

- **Region.** A document counts for one region or for all. A question without a region, when there are several, is sent back instead of guessed. The search filters by region before anything is scored, so another country's rule can't even be the "closest passage".
- **Follow-up.** The question before is used only if the new one is short and points back ("it", "that", "and..."). Every new word must be in the source that answers, or the earlier question would just be answered twice.
- **Refusal.** The reply carries `closest`, never in `citations` and never in `text`. Withdrawing a question because the closest passage was enough teaches the system nothing: only an expert's words are served as fact.
- **Two programs at once.** The service and the command line share the index and the ledger, so both read the file again when it has changed. Two *writes* in the same instant are not protected against; that needs a database.

## Design Decisions

The core architecture follows from two constraints:

1. **Abstention is the feature**: low-confidence answers do more harm than "I don't know, let me ask an expert." This requires measurable evidence, not LLM self-report.
2. **Learning from production**: every refused answer becomes a training case once the SME responds, so the system improves with use.

Retrieval backends are swappable because no single deployment environment is universal: local development needs zero-cloud operation, cloud deployments benefit from vector search, and hybrid scenarios exist.

The confidence composite is explicitly not a probability before calibration, because measuring raw evidence (cosine similarities, span coverage) produces scores on scales that do not sum to one. Logistic regression over those features is what turns evidence into probability.

The dual-threshold design exists because a single threshold would force a choice: either use the raw composite and accept that 0.90 means "this much evidence" rather than "90% correct," or require calibration before the system can run at all. Shipping both lets the system operate immediately (threshold gate) while providing an honest calibrated mode once training data exists (calibrated gate).

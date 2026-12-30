# ADR 007: Whether the Question Is Covered Decides, More Than Similarity

## Status

Accepted

## Context

Without a model, the answer is copied from a document. Two signals decided whether to give it:
similarity between question and passage, and citation coverage. The second was always 1.0,
because copied text supports itself. So any question that shared a few words with a document was
answered, including questions the documents say nothing about.

Similarity alone does not separate them either. In the tuning questions, "What insurance do
window covering suppliers need?" scores 0.52, though no document mentions insurance, while "Which
standard must charging circuits comply with?" scores 0.29 and is answered word for word.

## Decision

Measure `question_coverage`: the share of the question's meaningful words that appear in the
passage, with rare words counting most. A word found in no document counts more than any other.
"Insurance" is missing, so that question is refused.

It carries the largest weight. Citation coverage is `None` for copied answers, following ADR 006.
The weights and the 0.60 threshold (0.55 since ADR 008) were chosen on 16 questions and then checked on 16 others.

When a question asks for a figure ("how long", "what temperature"), passages containing a number
are preferred.

## Consequences

- On the 16 questions kept back, it answers 7 of the 8 it can and refuses all 8 it cannot.
- It works on words, not meaning. A question that uses different words from the document is more
  likely to be refused. That is the safer mistake here: an expert is asked, and the answer is kept.
- Breakdowns recorded before this change have `question_coverage` set to `None`.

## What Would Make Us Revisit This

- Refusals of answerable questions become the main complaint: measure by meaning instead of words.
- Enough judged answers exist to fit `CalibratedGate`, which learns its own weights.

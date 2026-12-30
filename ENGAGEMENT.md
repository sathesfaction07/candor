# Engagement readout: Candor

How this project would be scoped, delivered and handed over if it were a customer engagement.
The customer is a composite: an operations team whose procedures live in long SOP documents, not
a named company. Every claim below points at a test in this repository; anything not measured is
labelled as such.

## The customer and what they asked for

New analysts spend their first months asking senior colleagues where a procedure is written down.
The senior colleagues are the bottleneck, and their answers never make it back into the SOPs.

**The ask:** "A chatbot over our SOPs."

## What discovery found

| Observed | What it meant |
|:--|:--|
| A wrong answer about a procedure costs more than no answer | The assistant has to be allowed to refuse, and refusing must be the designed path, not an error |
| A first attempt scored its own confidence from response length and formatting | Confidence has to come from evidence (retrieval support, how much of the question is covered, citation coverage, agreement between models), and the breakdown has to be visible to a reviewer |
| The real knowledge is in experts' heads, not the documents | Every refusal should become a precise question for an expert, and the expert's answer should make the next identical question succeed |
| The customer will ask "how accurate is it?" | A threshold on an evidence score is not a probability. Claiming "90% confident" requires calibration on labelled outcomes, which do not exist on day one |
| Staff ask in the middle of a case, with ten tabs open | The answer has to come to the browser they are in, not live in another tool |
| Rules differ by country, and files have the same names | The region is part of every question, and is never guessed |

**What was deliberately not built:** a chat window. People here want one rule, not a conversation. A
small browser window asks, and one plain page is all the expert needs.

## What was delivered

- Ingestion of PDF (with page numbers), text and markdown, sentence-aware chunking.
- Three retrieval backends behind one interface: local keyword search with no dependencies,
  ChromaDB, and a managed knowledge base.
- A browser extension for staff and a page for the expert, both on the same small service.
- Regions, follow-up questions, and the closest passage shown with every refusal.
- A confidence breakdown on every answer, with "not measured" modelled as `None` rather than 0.
- An abstention gate, an expert-question generator, a knowledge-gap ledger, and the loop that
  folds an expert's answer back into the index.
- Feedback on every answer given, which with the refusals is what the calibrated gate learns from.
- Calibration machinery (reliability bins, expected calibration error, Brier score) ready for the
  day labelled outcomes exist.

## Proof that it works

| Claim | Evidence | Reproduce |
|:--|:--|:--|
| The loop closes: abstain, ask the expert, answer next time | End-to-end test of the whole path | `pytest tests/e2e/test_workflow.py` |
| Unmeasured agreement is never treated as disagreement | Test asserts it scores strictly higher than measured disagreement | `pytest tests/unit/test_confidence.py` |
| A probability-style threshold on a raw score would refuse almost everything | The end-to-end test shows a strict gate still refusing after the expert's answer, and the shipped evidence gate answering | `pytest tests/e2e/test_workflow.py` |
| It stays quiet when the documents do not answer | 40 questions kept back from tuning: all 16 without an answer were refused, and no answer came from a wrong rule. It answered 7 of 8 careful questions, but only 5 of 16 in the words staff use; for 8 more it showed the right rule and said it wasn't sure | `pytest tests/unit/test_evals.py` |
| One country's rule is never used for another | Tests with two rulebooks of the same name | `pytest tests/unit/test_browser_window.py` |
| The person who asked learns what the expert said | Test of the extension's own scripts | `cd extension && npm test` |
| The classifier refuses to train on refusals alone | A ledger of gaps is one class; fitting raises and says both classes are needed | `pytest tests/unit/test_cli.py` |

The whole suite runs with no cloud credentials: `pytest`.

## What is not yet proven, and how the engagement would prove it

**Answer accuracy on the customer's own questions has not been measured.** That is the first task
of phase 1 below, not a footnote: build a set of real questions with expert-approved answers, then
report accuracy among the questions answered and the rate of abstention, and pick the threshold
from that trade-off together with the customer.

**The words staff really use are the weak point**, as the 5 of 16 shows. Two remedies are ready to be
measured in phase 1: the "Also asked as" lines, filled from the real questions, and the search by
meaning.

## Rollout plan

| Phase | What changes | Gate to move on |
|:--|:--|:--|
| 1. Shadow | Experts receive every question with Candor's answer or refusal attached; they answer as usual and mark Candor right or wrong | A few hundred labelled outcomes; calibration error measured; threshold agreed with the customer |
| 2. Assist | New analysts see Candor's answer with its evidence breakdown; refusals go to experts as precise questions | Expert time per question falls; no wrong answer above the agreed threshold goes unflagged |
| 3. Self-serve | Answers above the calibrated threshold are shown without an expert in the loop | Accuracy above threshold holds on a fresh sample each month |

## Risks and open items

- **Labelled outcomes are the real dependency.** Without accepted or rejected answers, the gate
  stays uncalibrated. Collecting them is a workflow change for the experts and has to be agreed
  in phase 1.
- **Citation coverage means something only when a model writes the answer.** For copied answers it
  is reported as not measured, and the decision rests on whether the passage covers the question.
- **What an expert says is served as fact.** Set `SB_EXPERT_TOKEN` before anyone else can reach
  the API.

## Feedback for the platform team

"Learn from what the assistant could not answer" is a common request, and a ledger of refusals
alone cannot train anything: it holds negatives only. A managed answer-feedback capture (accepted
or rejected, tied to the retrieval trace) would turn a frequent customer request into something
that works by default.

# ADR 008: What the Browser Window Needed

## Status

Accepted. This came with the merge of Marginalia, a separate project that showed staff the right rule inside their browser.

## Context

Marginalia found rules well but could not refuse firmly, and nobody saw the questions it couldn't answer. Candor refused firmly but lived in a command line. Putting them together showed three faults in Candor when it was tried with Marginalia's rules and questions:

1. "Which template do I use for a first rejection?" was answered with the rule for the *second*. The list of words to ignore came from scikit-learn, and that list holds "first", "third", "fire", "serious" and "empty".
2. Two short rules could share one chunk, so the answer to one question quoted the rule next to it.
3. It refused 15 of 16 plainly worded questions, and the person was left with nothing.

## Decision

- Candor has its own short list of words to ignore.
- Chunks end where a section ends, and carry their headings.
- A refusal shows the closest passage, marked as not an answer. The person can take the question back if it was enough.
- A question is refused if a word missing from the chosen passage is in another one.
- A line "Also asked as: ..." is searched but never quoted.
- The gate moved from 0.60 to 0.55. It sits just above the strongest evidence for an unanswerable question (0.51) in the halves used for tuning.

## Consequences

- On the 24 staff questions kept back: 5 answered, none wrongly, 8 more shown the right rule with "not sure", all 8 without an answer refused.
- One correct answer in the tuning half was lost to the "another passage" rule. It also removed the only wrong one.
- Documents indexed before this change should be ingested again.

## What Would Make Us Revisit This

- Real questions from staff, which will show whether words or meaning should do the matching.

# Candor

**Staff ask a question about company rules, in the browser where they already work. They get an answer with its source, or an expert gets a clear question.**

Candor never fills a gap with a guess. If the documents don't answer a question, it says so, shows the closest passage it has, and writes the question down for an expert. When the expert replies, that reply answers the next person.

How this would be planned, tested and rolled out for a real team: [ENGAGEMENT.md](ENGAGEMENT.md).

## See it work

Three questions from a team that handles appeals, and what Candor does with each.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/demo/demo-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-wide.svg">
  <img src="docs/demo/demo-light-wide.svg" width="860" alt="Candor demo: an assistant that says “I’m not sure” instead of guessing. The same scenes are written out below.">
</picture>

<details>
<summary>Read the demo as text</summary>

**1. Each country’s own rule.** A member of staff asks: How old can a test report be?

- *Asked for the US:* “…comes from an accredited lab, and is less than 3 years old.” **✓ Copied from the American rules, with its source.**
- *Asked for Germany:* “…comes from an accredited lab, and is less than 5 years old.” **✓ The German rule. The two are never mixed.**

**2. Not sure, and says so.** A member of staff types: Merchant sent a Spanish document

- *What it finds:* A rule about languages. It never mentions Spanish.
- *What Candor says:* Asks the expert, and shows the closest rule. “For any other language, ask for a certified translation”. **✓ Is that what you needed? Then the expert is left alone.**

**3. The expert replies, once.** A member of staff asks: Which lab do we send toy drones to?

- *The first time:* No rule says which lab. “Not answered: the evidence was too weak to rely on”. **✓ Writes the expert a question.**
- *After the expert’s reply:* “Toy drones go to the Pune lab. Book a slot two weeks ahead.” **✓ Nobody has to ask the expert twice.**

It would rather ask than guess. This is the real program, with no AI model. The rules and the expert’s reply are invented samples.

This is the real program as it comes, with no AI model: [run it yourself](docs/demo/run.py). The rules and the expert's reply are invented samples. Of 16 plainly worded questions kept back from tuning, it answered 5, all from the right rule, and for 8 more it said it wasn't sure but showed the right rule. It refused all 8 that no rule answers.

</details>

## What It Does

- **Answers from your documents.** Without any AI model, the answer is a passage copied from a PDF, text or markdown file, with the file, page and heading it came from. Nothing leaves the computer.
- **Refuses when it isn't sure.** Every answer comes with the evidence for it. Under a set limit there is no answer, only the closest passage, clearly marked as such.
- **Keeps countries apart.** Documents can belong to a region. The German rule is never used for the United States, and an expert's reply counts only for the region the question was about.
- **Understands a follow-up.** "And how old can it be?" is read together with the question before it, but only if the source covers the new part too.
- **Asks the expert once.** The same question from five people is one question with "asked 5 times" beside it, and the most wanted come first. If the closest passage was enough after all, one click takes the question back.

## Try It

You need Python 3.11 or newer.

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -e "."
```

Give it the sample rules of two countries, then ask:

```bash
candor ingest data/us --region US
candor ingest data/de --region DE
candor ask --region US "How old can a test report be?"
```

`ingest` also takes your own file or folder. Leave `--region` out for documents that count everywhere.

### In the browser

1. Run `candor serve` and leave it running.
2. In Chrome, open `chrome://extensions`, switch on "Developer mode", choose "Load unpacked" and pick the `extension` folder.
3. Click Candor's icon on any page and ask.

The expert opens `http://127.0.0.1:8000/expert`, sees the open questions and types the replies. The person who asked finds the reply in the same small window.

The extension can't read the pages you visit. It talks only to the service on your own computer.

### From the command line

This is real output, shortened:

```
$ candor ask --region US "Which lab do we send toy drones to?"
=== ABSTAINED ===
Not answered: the evidence was too weak to rely on (composite 0.23)
Gap ID: 884256c9-4bca-46a9-8ede-bf791360f613

$ candor answer 884256c9-4bca-46a9-8ede-bf791360f613 \
    "Toy drones go to the Pune lab. Book a slot two weeks ahead."
✓ Gap 884256c9-4bca-46a9-8ede-bf791360f613 answered and indexed

$ candor ask --region US "Which lab do we send toy drones to?"
=== Answer ===
Toy drones go to the Pune lab. Book a slot two weeks ahead.
Was this right? candor feedback d6694f42 right|wrong
```

`candor gaps` lists what is waiting for an expert.

## Does It Know When to Stay Quiet?

Two sets of questions, each with an answer key. One half was used to choose the settings, the other half was kept back. These are the halves kept back:

| | Answered, from the right rule | Answered from a wrong one | Not sure, but showed the right rule | Not sure, and didn't | Rightly refused |
|---|---|---|---|---|---|
| Plain staff questions about 12 short rules (24) | 5 | 0 | 8 | 3 | 8 of 8 |
| Careful questions about two safety documents (16) | 7 | 0 | 1 | 0 | 8 of 8 |

- **Staff questions are the hard ones.** "Two open tickets about the same item" shares hardly a word with the rule about duplicate cases. Candor matches words, so it often says "not sure" here. That is the mistake it is meant to make.
- **You can teach it your words.** A line such as `Also asked as: sold out, out of stock.` under a rule helps to find it, and is never quoted.
- The sets are small and the documents are samples. Measure on your own questions before relying on it.

`pytest tests/unit/test_evals.py` repeats both.

## How It Decides

The evidence is a weighted average of what could be measured:

| Evidence | What it asks | Measured |
|---|---|---|
| Question coverage | How much of the question is in the passage? Rare words count most | always |
| Retrieval support | How similar are the question and the passage? | always |
| Citation coverage | Does the source support each sentence, numbers included? | only if a model wrote the answer |
| Agreement | Do two models say the same? | only if two models answered |

- What wasn't measured is reported as "not measured", never as zero.
- If a word of the question is missing from the passage but another passage has it, Candor refuses. "The lab report is in Chinese" fits the rule on lab reports, but the rule on languages is the one that matters.
- **The result is not a probability.** 0.55 is a limit on evidence, not "55% sure". Once people have marked enough answers right or wrong (`candor feedback`), `candor train` fits a second gate whose 0.90 does mean about nine right in ten. Until then it is switched off.

See [ARCHITECTURE.md](ARCHITECTURE.md) and the decision records in `docs/adr/`.

## Settings

All are environment variables.

| Setting | Meaning | Normally |
|---|---|---|
| `SB_RETRIEVAL_BACKEND` | `keyword`, `chromadb` (by meaning, `pip install -e ".[vector]"`) or `bedrock_kb` (Amazon, paid) | `keyword` |
| `SB_EVIDENCE_GATE` | Evidence needed for an answer | 0.55 |
| `SB_CONFIDENCE_GATE` | Probability needed, once `train` has been run | 0.90 |
| `SB_EXPERT_TOKEN` | If set, only someone with this token can reply as the expert or judge an answer | not set |
| `SB_ENSEMBLE` | Two models on Amazon Bedrock write the answer and are compared. Amazon charges for it | off |
| `SB_ENSEMBLE_MODELS_STR` | Which models, separated by commas | two Claude models |
| `SB_BEDROCK_KB_ID`, `SB_BEDROCK_REGION`, `SB_REGIONS_STR` | The Bedrock knowledge base, where it is, and the regions its documents are marked with | not set |
| `SB_INDEX_PATH`, `SB_LEDGER_PATH`, `SB_OUTCOMES_PATH`, `SB_CLASSIFIER_PATH` | Where it keeps the index, the questions, the judged answers and the trained gate | this folder |

## Tests

```bash
pip install -e ".[dev]"
pytest
cd extension && npm test
```

They need no account, no key and no internet.

## Limits

- **It matches words, not meaning.** The ChromaDB option searches by meaning. It has tests, but its answers haven't been measured on the questions above.
- **One computer.** `candor serve` answers only on the computer it runs on, and there is no sign-in. For a team it needs a server with a sign-in in front of it, and `SB_EXPERT_TOKEN` set: what an expert says is served as fact.
- **An expert's reply is used word for word**, and nobody checks it a second time.
- **A refusal can't teach it.** The gaps are all refusals, so `train` needs people to mark answers as well, and says so if there are none.
- **The Bedrock models and the Bedrock knowledge base** were tested with stand-ins, never against the paid service. An expert's reply can't be added to such a knowledge base from here; the program says so. The same goes for the Amazon SageMaker training jobs in `learning/sagemaker/`.
- **Scanned PDFs** have no text in them. They are reported, not read.
- The extension was tried in a browser with a stand-in for Chrome's own storage, and by its tests. It hasn't been through the Chrome Web Store.

## License

MIT

"""The words in a text that carry its meaning, in a form that can be compared."""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Words a question is built from, not what it is about.
_ASKING = frozenset(
    """
    exact exactly tell say says mean means require requires required requirement requirements
    apply applies need needs happen happens happened allow allowed permit permitted long
    """.split()  # noqa: SIM905 -- a word list reads better as words
)


def stem(word: str) -> str:
    """Folds plurals and common endings together, so "magnets" matches "magnet"."""
    for ending in ("ingly", "edly", "ing", "ies", "ied", "ed", "es", "s", "ly"):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.endswith("ss"):
            word = word[: -len(ending)] + ("y" if ending in ("ies", "ied") else "")
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def word_list(text: str) -> list[str]:
    return [
        stem(w)
        for w in re.findall(r"[^\W_]+(?:\.\d+)?", text.lower())
        if w not in ENGLISH_STOP_WORDS and w not in _ASKING and (len(w) > 1 or w.isdigit())
    ]


def content_words(text: str) -> set[str]:
    return set(word_list(text))


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))

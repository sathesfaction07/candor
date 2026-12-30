"""The words in a text that carry its meaning, in a form that can be compared."""

import re

# Words that say nothing about the subject. Written out here on purpose: the usual list, the one
# in scikit-learn, also throws away "first", "third", "fire", "serious", "thin" and "empty", and
# then the rule for a second refusal is as good an answer about the first.
_SAYS_NOTHING = frozenset(
    """
    a about after again all also am an and any are as at be been before being but by can cannot
    could did do does doing don for from get gets give given go goes going got had has have having
    he her here hers him his how however i if in into is isn it its itself just let like ll make
    may me might mine more most must my myself no nor not now of off on or other our ours out over
    please re s say says shall she should so some still such t tell tells than that the their
    theirs them then there therefore these they thing things this those to too up us use used
    using ve very want was we were what whatever when where whether which while who whom whose why
    will with within without would yet you your yours
    """.split()  # noqa: SIM905 -- a word list reads better as words
)
# Words a question is built from, not what it is about.
_ASKING = frozenset(
    """
    exact exactly mean means require requires required requirement requirements
    apply applies need needs happen happens happened allow allowed permit permitted long
    """.split()  # noqa: SIM905
)


_ENDINGS = ("ingly", "edly", "ions", "ion", "ings", "ing", "ies", "ied", "ed", "es", "s", "ly")


def stem(word: str) -> str:
    """Folds plurals and common endings together, so "magnets" matches "magnet"."""
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.endswith("ss"):
            word = word[: -len(ending)] + ("y" if ending in ("ies", "ied") else "")
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def word_list(text: str) -> list[str]:
    return [
        stem(w)
        for w in re.findall(r"[^\W_]+(?:\.\d+)?", text.lower())
        if w not in _SAYS_NOTHING and w not in _ASKING and (len(w) > 1 or w.isdigit())
    ]


def content_words(text: str) -> set[str]:
    return set(word_list(text))


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))

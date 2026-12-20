"""Tiny text helpers shared by the offline embeddings and the extractive answerer."""

import re

STOP_WORDS = set("""a an the is are was were be been being of to in on at by for and or with what which who
whom how why when where does do did can could should would will this that these those it its about me my
i you your we our tell explain please give list show than then there their they them from as into also
not no""".split())


def stem(word: str) -> str:
    """Very light stemmer: churns/churned/churning -> churn, payments -> payment."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suffix) and not word.endswith("ss"):
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-\.%]*[a-z0-9%]|[a-z0-9]", text.lower())
    return [stem(w) for w in words if w not in STOP_WORDS]

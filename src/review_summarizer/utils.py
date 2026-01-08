from __future__ import annotations

import re
from typing import Iterable, List


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def split_sentences(text: str) -> List[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    # naive sentence split (works fine for english reviews in these datasets)
    sents = _SENT_SPLIT.split(text)
    return [s.strip() for s in sents if s.strip()]


def truncate_words(text: str, max_words: int) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + " …"


def flatten(list_of_lists: Iterable[Iterable[str]]) -> List[str]:
    out: List[str] = []
    for xs in list_of_lists:
        out.extend(list(xs))
    return out

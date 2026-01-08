from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import math

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..utils import split_sentences, normalize_whitespace


@dataclass
class TextRankConfig:
    max_sentences: int = 3  # max answer len
    min_sentence_len: int = 20
    max_sentence_len: int = 300 


def _filter_sents(sents: List[str], cfg: TextRankConfig) -> List[str]:
    out = []
    for s in sents:
        s = normalize_whitespace(s)
        if len(s) < cfg.min_sentence_len:
            continue
        if len(s) > cfg.max_sentence_len:
            continue
        out.append(s)
    return out


def textrank_summarize(text: str, cfg: TextRankConfig = TextRankConfig()) -> Tuple[str, List[str]]:
    """Simple TextRank"""
    sents = _filter_sents(split_sentences(text), cfg)
    if not sents:
        return "", []

    if len(sents) <= cfg.max_sentences:
        return " ".join(sents), sents

    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(sents)
    sim = cosine_similarity(X)

    # build graph
    g = nx.Graph()
    for i in range(len(sents)):
        g.add_node(i)
    for i in range(len(sents)):
        for j in range(i + 1, len(sents)):
            w = float(sim[i, j])
            if w > 0:
                g.add_edge(i, j, weight=w)

    scores = nx.pagerank(g, weight="weight")
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    top_ids = sorted([i for i, _ in ranked[: cfg.max_sentences]])
    chosen = [sents[i] for i in top_ids]
    return " ".join(chosen), chosen

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from rouge_score import rouge_scorer
from functools import lru_cache

from .utils import normalize_whitespace


@dataclass
class RougeResult:
    rouge1_f: float
    rouge2_f: float
    rougel_f: float


def compute_rouge(pred: str, refs: List[str]) -> RougeResult:
    pred = normalize_whitespace(pred)
    refs = [normalize_whitespace(r) for r in refs if normalize_whitespace(r)]
    if not pred or not refs:
        return RougeResult(0.0, 0.0, 0.0)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    best: Optional[Tuple[float, float, float]] = None
    for r in refs:
        s = scorer.score(r, pred)
        tup = (s["rouge1"].fmeasure, s["rouge2"].fmeasure, s["rougeL"].fmeasure)
        if best is None or tup[2] > best[2]:
            best = tup

    assert best is not None
    return RougeResult(*best)


@dataclass
class BertScoreResult:
    precision: float
    recall: float
    f1: float


@lru_cache(maxsize=8)
def _get_bertscore_scorer(lang: str, model_type: str | None, rescale_with_baseline: bool):

    from bert_score import score as bert_score  # type: ignore

    def _score(cands, refs):
        return bert_score(
            cands=cands,
            refs=refs,
            lang=lang,
            model_type=model_type,
            rescale_with_baseline=rescale_with_baseline,
            verbose=False,
        )
    return _score


def compute_bertscore(
    pred: str,
    refs: List[str],
    *,
    lang: str = "en",
    model_type: Optional[str] = None,
    rescale_with_baseline: bool = True,
) -> BertScoreResult:
    pred = normalize_whitespace(pred)
    refs = [normalize_whitespace(r) for r in refs if normalize_whitespace(r)]
    if not pred or not refs:
        return BertScoreResult(0.0, 0.0, 0.0)

    score_fn = _get_bertscore_scorer(lang, model_type, rescale_with_baseline)

    # one call for all references (fast)
    cands = [pred] * len(refs)
    P, R, F1 = score_fn(cands, refs)

    # best-of-references by F1
    f1_list = F1.tolist()
    best_idx = max(range(len(f1_list)), key=lambda i: f1_list[i])

    return BertScoreResult(
        precision=float(P[best_idx].item()),
        recall=float(R[best_idx].item()),
        f1=float(F1[best_idx].item()),
    )


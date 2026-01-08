from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

from .utils import split_sentences, normalize_whitespace, truncate_words
from .summarizers.extractive_textrank import textrank_summarize, TextRankConfig
from .summarizers.hf_abstractive import HFSummarizer, HFSummarizerConfig


@dataclass
class SentimentConfig:
    enabled: bool = False

    sentiment_model_path: str = "bert-mini-amazon-polarity/checkpoint-2346"

    device: str = "cpu"
    batch_size: int = 32
    max_length: int = 512

    max_pros: int = 5
    max_cons: int = 5
    pos_threshold: float = 0.62
    neg_threshold: float = 0.38


class SentimentAnalyzer:
    """
    Tiny sentiment analyzer wrapper around a local HF checkpoint
    (AutoModelForSequenceClassification).
    """

    def __init__(self, cfg: SentimentConfig):
        self.cfg = cfg
        self._tokenizer = None
        self._model = None
        self._device = None
        self._pos_label_id = 1  # fallback

    def _load(self):
        if self._model is not None and self._tokenizer is not None:
            return

        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        ckpt = Path(self.cfg.sentiment_model_path)
        if not ckpt.exists():
            ckpt2 = Path(__file__).resolve().parents[1] / self.cfg.sentiment_model_path
            if ckpt2.exists():
                ckpt = ckpt2
            else:
                raise FileNotFoundError(
                    f"Sentiment checkpoint not found: {self.cfg.sentiment_model_path} "
                    f"(also tried {ckpt2})"
                )

        self._tokenizer = AutoTokenizer.from_pretrained(str(ckpt), use_fast=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
        self._model.eval()

        if self.cfg.device.startswith("cuda") and torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")
        self._model.to(self._device)

        # infer which label is "positive"
        # common cases:
        #  - id2label: {0:"NEGATIVE",1:"POSITIVE"}
        #  - id2label: {0:"LABEL_0",1:"LABEL_1"}
        id2label = getattr(self._model.config, "id2label", None) or {}
        pos_id = None
        for i, lab in id2label.items():
            if isinstance(lab, str) and lab.upper().startswith("POS"):
                pos_id = int(i)
                break
        self._pos_label_id = 1 if pos_id is None else pos_id

    def _predict_pos_prob(self, texts: List[str]) -> List[float]:
        self._load()
        assert self._tokenizer is not None and self._model is not None and self._device is not None

        import torch

        probs: List[float] = []
        bs = max(1, int(self.cfg.batch_size))

        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            enc = self._tokenizer(
                batch,
                truncation=True,
                max_length=self.cfg.max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._model(**enc)
                logits = out.logits
                p = torch.softmax(logits, dim=-1)[:, self._pos_label_id]
                probs.extend([float(x) for x in p.detach().cpu().tolist()])

        return probs

    def classify(self, text: str) -> Dict[str, float | str]:
        """
        Returns:
          {"label": "positive"/"negative", "score": confidence}
        """
        text = normalize_whitespace(text)
        if not text:
            return {"label": "neutral", "score": 0.0}

        p = self._predict_pos_prob([text])[0]
        if p >= 0.5:
            return {"label": "positive", "score": p}
        else:
            return {"label": "negative", "score": 1.0 - p}

    def pros_cons_from_sentences(self, sentences: List[str]) -> Tuple[List[str], List[str]]:
        """
        Score each sentence by P(positive) and select best pros/cons.
        """
        sents = [normalize_whitespace(s) for s in sentences if normalize_whitespace(s)]
        if not sents:
            return [], []

        probs = self._predict_pos_prob(sents)
        scored = list(zip(sents, probs))

        # candidates above/below thresholds
        pros_cand = [(s, p) for s, p in scored if p >= self.cfg.pos_threshold]
        cons_cand = [(s, p) for s, p in scored if p <= self.cfg.neg_threshold]

        # sort: pros by highest p, cons by lowest p
        pros_cand.sort(key=lambda x: x[1], reverse=True)
        cons_cand.sort(key=lambda x: x[1])

        pros = [truncate_words(s, 22) for s, _ in pros_cand[: self.cfg.max_pros]]
        cons = [truncate_words(s, 22) for s, _ in cons_cand[: self.cfg.max_cons]]

        # fallback if thresholds too strict: take top-N extremes
        if len(pros) < self.cfg.max_pros:
            scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)
            for s, p in scored_sorted:
                if len(pros) >= self.cfg.max_pros:
                    break
                if truncate_words(s, 22) not in pros:
                    pros.append(truncate_words(s, 22))

        if len(cons) < self.cfg.max_cons:
            scored_sorted = sorted(scored, key=lambda x: x[1])
            for s, p in scored_sorted:
                if len(cons) >= self.cfg.max_cons:
                    break
                if truncate_words(s, 22) not in cons:
                    cons.append(truncate_words(s, 22))

        return pros[: self.cfg.max_pros], cons[: self.cfg.max_cons]


@dataclass
class PipelineConfig:
    n_topics: int = 5
    top_topic_terms: int = 6
    evidence_per_bucket: int = 2
    max_evidence_chars: int = 220

    max_sentences: int = 256
    max_sentence_chars: int = 512

    method: str = "hf"  # 'hf' or 'textrank'

    textrank_cfg: TextRankConfig = field(default_factory=lambda: TextRankConfig(max_sentences=3))
    hf_cfg: HFSummarizerConfig = field(
        default_factory=lambda: HFSummarizerConfig(max_new_tokens=128, min_new_tokens=22)
    )

    sentiment: SentimentConfig = field(default_factory=SentimentConfig)


def _trim_sentences(sents: List[str], cfg: PipelineConfig) -> List[str]:
    out = []
    for s in sents:
        s = normalize_whitespace(s)
        if not s:
            continue
        if len(s) > cfg.max_sentence_chars:
            s = s[: cfg.max_sentence_chars].rstrip() + "…"
        out.append(s)
        if len(out) >= cfg.max_sentences:
            break
    return out


def _topic_model(sentences: List[str], cfg: PipelineConfig) -> Tuple[List[int], List[List[str]]]:
    """Returns: cluster_id per sentence, and top terms per cluster."""
    if len(sentences) < 3:
        return [0] * len(sentences), []

    n_clusters = min(cfg.n_topics, max(2, int(np.sqrt(len(sentences)))))

    vec = TfidfVectorizer(stop_words="english", max_features=8000)
    X = vec.fit_transform(sentences)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = km.fit_predict(X)

    terms = np.array(vec.get_feature_names_out())
    top_terms: List[List[str]] = []
    for k in range(n_clusters):
        center = km.cluster_centers_[k]
        idx = np.argsort(center)[::-1][: cfg.top_topic_terms]
        top_terms.append(terms[idx].tolist())
    return labels.tolist(), top_terms


def _pick_evidence(sentences: List[str], labels: List[int], cfg: PipelineConfig) -> List[Dict]:
    buckets: Dict[int, List[str]] = {}
    for s, lab in zip(sentences, labels):
        buckets.setdefault(lab, []).append(s)

    evidence = []
    for lab, sents in buckets.items():
        scored = sorted(sents, key=lambda x: len(x), reverse=True)
        for s in scored[: cfg.evidence_per_bucket]:
            evidence.append(
                {
                    "topic_id": int(lab),
                    "quote": truncate_words(s, 40)[: cfg.max_evidence_chars],
                }
            )
    return evidence


def _pros_cons_heuristic(sentences: List[str]) -> Tuple[List[str], List[str]]:
    """Fallback heuristic pros/cons from keywords."""
    pos_kw = re.compile(r"\b(good|great|excellent|amazing|love|loved|perfect|best|recommend|awesome)\b", re.I)
    neg_kw = re.compile(r"\b(bad|terrible|awful|worst|hate|hated|poor|disappoint|broken|refund)\b", re.I)

    pros = []
    cons = []
    for s in sentences:
        if pos_kw.search(s) and len(pros) < 5:
            pros.append(truncate_words(s, 22))
        if neg_kw.search(s) and len(cons) < 5:
            cons.append(truncate_words(s, 22))
        if len(pros) >= 5 and len(cons) >= 5:
            break
    return pros, cons


class ReviewSummarizationPipeline:
    def __init__(self, cfg: Optional[PipelineConfig] = None):
        self.cfg = cfg or PipelineConfig()

        self.hf: Optional[HFSummarizer] = None
        if self.cfg.method == "hf":
            self.hf = HFSummarizer(self.cfg.hf_cfg)

        # sentiment
        self.sentiment: Optional[SentimentAnalyzer] = None
        if self.cfg.sentiment.enabled:
            self.sentiment = SentimentAnalyzer(self.cfg.sentiment)

    def summarize_item(self, text: str, title: str = "", item_id: Optional[int] = None) -> Dict:
        sents = _trim_sentences(split_sentences(text), self.cfg)
        trimmed_text = " ".join(sents)

        labels, top_terms = _topic_model(sents, self.cfg) if sents else ([], [])
        evidence = _pick_evidence(sents, labels, self.cfg) if sents else []

        # summarization
        if self.cfg.method == "textrank":
            short_summary, picked = textrank_summarize(trimmed_text, self.cfg.textrank_cfg)
        else:
            short_summary = self.hf.summarize(trimmed_text) if self.hf else ""
            picked = []

        if self.sentiment and sents:
            pros, cons = self.sentiment.pros_cons_from_sentences(sents)
            summary_sent = self.sentiment.classify(short_summary) if short_summary else {"label": "neutral", "score": 0.0}
        else:
            pros, cons = _pros_cons_heuristic(sents)
            summary_sent = {"label": "neutral", "score": 0.0}

        topics = []
        if top_terms:
            for i, terms in enumerate(top_terms):
                topics.append({"topic_id": i, "terms": terms})

        return {
            "item_id": item_id,
            "title": title,
            "short_summary": short_summary,
            "pros": pros,
            "cons": cons,
            "summary_sentiment": summary_sent,
            "topics": topics,
            "evidence": evidence,
            "meta": {
                "n_input_sentences": len(sents),
                "method": self.cfg.method,
                "sentiment_enabled": bool(self.cfg.sentiment.enabled),
                "sentiment_checkpoint": self.cfg.sentiment.sentiment_model_path if self.cfg.sentiment.enabled else None,
            },
        }

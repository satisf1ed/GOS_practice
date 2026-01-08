from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from transformers import pipeline
import torch

from ..settings import MODEL
from ..utils import normalize_whitespace, split_sentences


@dataclass
class HFSummarizerConfig:
    model_name: str = MODEL.summarization_model_name
    device: str = MODEL.device
    max_new_tokens: int = 128
    min_new_tokens: int = 20
    max_chunk_words: int = 220
    overlap_words: int = 64


class HFSummarizer:
    def __init__(self, cfg: Optional[HFSummarizerConfig] = None):
        self.cfg = cfg or HFSummarizerConfig()
        device_id = 0 if (self.cfg.device.startswith("cuda") and torch.cuda.is_available()) else -1
        self.pipe = pipeline(
            "summarization",
            model=self.cfg.model_name,
            device=device_id,
        )

    def _chunk_words(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= self.cfg.max_chunk_words:
            return [text]

        chunks: List[str] = []
        step = self.cfg.max_chunk_words - self.cfg.overlap_words
        for start in range(0, len(words), step):
            end = min(len(words), start + self.cfg.max_chunk_words)
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end == len(words):
                break
        return chunks

    def summarize(self, text: str) -> str:
        text = normalize_whitespace(text)
        if not text:
            return ""
        chunks = self._chunk_words(text)

        # map
        partials = []
        for ch in chunks:
            out = self.pipe(
                ch,
                max_new_tokens=self.cfg.max_new_tokens,
                min_new_tokens=self.cfg.min_new_tokens,
                do_sample=False,
            )[0]["summary_text"]
            partials.append(normalize_whitespace(out))
        if len(partials) == 1:
            return partials[0]
        
        # reduce
        joined = " ".join(partials)
        out = self.pipe(
            joined,
            max_new_tokens=self.cfg.max_new_tokens,
            min_new_tokens=self.cfg.min_new_tokens,
            do_sample=False,
        )[0]["summary_text"]
        return normalize_whitespace(out)

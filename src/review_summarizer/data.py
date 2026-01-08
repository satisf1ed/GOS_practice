from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path
import json
import os
import shutil
import zipfile
from urllib.request import Request, urlopen

import pandas as pd

from .settings import PATHS
from .utils import normalize_whitespace


@dataclass
class OpinosisItem:
    item_id: int
    topic: str
    review_sents: List[str]
    gold_summaries: List[str]


def download_opinosis_to_disk(raw_dir: Optional[Path] = None) -> Path:
    raw_dir = raw_dir or PATHS.data_raw
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "opinosis.jsonl"

    urls = [
        "https://archive.ics.uci.edu/static/public/191/opinosis%2Bopinion%2Bfrasl%2Breview.zip",
        "https://github.com/kavgan/opinosis-summarization/raw/master/OpinosisDataset1.0_0.zip",
    ]

    cache_dir = raw_dir / "_opinosis_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "opinosis.zip"
    extract_dir = cache_dir / "extracted"

    if not out_path.exists():
        _download_first_available(urls, zip_path)
        _safe_extract_zip(zip_path, extract_dir)
        root = _find_opinosis_root(extract_dir)

        items = _parse_opinosis_root(root)
        with out_path.open("w", encoding="utf-8") as f:
            for obj in items:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    return out_path


def _download_first_available(urls: List[str], dst: Path, timeout_s: int = 60) -> None:
    """Download from the first URL that works."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in urls:
        try:
            req = Request(url, headers={"User-Agent": "review-summarizer/1.0"})
            with urlopen(req, timeout=timeout_s) as r:
                data = r.read()
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to download Opinosis ZIP from all sources: {urls}") from last_err


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Extract ZIP safely (zip-slip protection) into a clean directory."""
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                continue
            target = extract_dir / member_path
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def _find_opinosis_root(extract_dir: Path) -> Path:
    """Find the directory that contains `topics/` and `summaries-gold/`."""
    def is_root(p: Path) -> bool:
        return (p / "topics").is_dir() and (p / "summaries-gold").is_dir()

    if is_root(extract_dir):
        return extract_dir

    max_depth = 4
    base_depth = len(extract_dir.parts)
    for dirpath, dirnames, _filenames in os.walk(extract_dir):
        p = Path(dirpath)
        if len(p.parts) - base_depth > max_depth:
            dirnames[:] = []
            continue
        if is_root(p):
            return p

    raise FileNotFoundError(
        f"Could not locate Opinosis root under {extract_dir}. Expected folders: topics/ and summaries-gold/"
    )


def _parse_opinosis_root(root: Path) -> List[dict]:
    topics_dir = root / "topics"
    summaries_dir = root / "summaries-gold"

    topic_files = sorted([p for p in topics_dir.iterdir() if p.is_file()])
    items: List[dict] = []
    for i, tf in enumerate(topic_files):
        topic_name = tf.stem
        if topic_name.endswith(".txt"):
            topic_name = topic_name[: -len(".txt")]

        raw_text = tf.read_text(encoding="utf-8", errors="ignore")
        review_sents = [normalize_whitespace(x) for x in raw_text.splitlines()]
        review_sents = [x for x in review_sents if x]

        gold: List[str] = []
        topic_sum_dir = summaries_dir / topic_name
        if topic_sum_dir.is_dir():
            for sf in sorted(topic_sum_dir.iterdir()):
                if sf.is_file():
                    s = normalize_whitespace(sf.read_text(encoding="utf-8", errors="ignore").strip())
                    if s:
                        gold.append(s)

        items.append(
            {
                "item_id": i,
                "topic": topic_name,
                "review_sents": review_sents,
                "gold_summaries": gold,
            }
        )
    return items


def load_opinosis(raw_path: Optional[Path] = None) -> List[OpinosisItem]:
    raw_path = raw_path or (PATHS.data_raw / "opinosis.jsonl")
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Run: python -m scripts.download_datasets --dataset opinosis"
        )

    items: List[OpinosisItem] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            items.append(
                OpinosisItem(
                    item_id=int(row["item_id"]),
                    topic=row["topic"],
                    review_sents=list(row["review_sents"]),
                    gold_summaries=list(row.get("gold_summaries", [])),
                )
            )
    return items


def build_item_corpus_opinosis(processed_dir: Optional[Path] = None, max_sents_per_item: int = 300) -> Path:
    processed_dir = processed_dir or PATHS.data_processed
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "opinosis_items.csv"

    items = load_opinosis()
    rows = []
    for it in items:
        sents = it.review_sents[:max_sents_per_item]
        text = " ".join(sents)
        rows.append(
            {
                "item_id": it.item_id,
                "title": it.topic,
                "text": text,
                "gold_summaries": " ||| ".join(it.gold_summaries),
                "n_sents": len(sents),
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def load_item_corpus(dataset: str) -> pd.DataFrame:
    if dataset == "opinosis":
        path = PATHS.data_processed / "opinosis_items.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run: python -m scripts.build_corpus --dataset opinosis"
            )
        return pd.read_csv(path)
    # raise ValueError(f"Unknown dataset: {dataset}")

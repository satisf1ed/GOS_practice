#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from review_summarizer.data import load_item_corpus
from review_summarizer.pipeline import ReviewSummarizationPipeline, PipelineConfig, SentimentConfig
from review_summarizer.settings import PATHS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["opinosis"], default="opinosis")
    p.add_argument("--item_id", type=int, default=0)
    p.add_argument("--method", choices=["hf", "textrank"], default="hf")
    p.add_argument("--out", type=str, default="")

    p.add_argument(
        "--path_to_sentiment_model",
        type=str,
        default="",
        help="Path to local sentiment checkpoint (e.g. bert-mini-amazon-polarity/checkpoint-2346). "
             "If provided, sentiment analysis will be enabled.",
    )
    p.add_argument(
        "--sentiment_device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for sentiment model. Use 'cuda' if available.",
    )
    p.add_argument(
        "--no_sentiment",
        action="store_true",
        help="Force-disable sentiment even if --path_to_sentiment_model is provided.",
    )

    args = p.parse_args()

    df = load_item_corpus(args.dataset)
    if args.item_id not in set(df["item_id"].tolist()):
        raise SystemExit(
            f"item_id {args.item_id} not found. available: {df['item_id'].min()}..{df['item_id'].max()}"
        )

    row = df[df["item_id"] == args.item_id].iloc[0]

    sentiment_cfg = SentimentConfig(
        enabled=bool(args.path_to_sentiment_model) and (not args.no_sentiment),
        sentiment_model_path=args.path_to_sentiment_model or SentimentConfig().sentiment_model_path,
        device=args.sentiment_device,
    )

    cfg = PipelineConfig(method=args.method, sentiment=sentiment_cfg)
    pipe = ReviewSummarizationPipeline(cfg)

    result = pipe.summarize_item(
        text=str(row["text"]),
        title=str(row["title"]),
        item_id=int(row["item_id"]),
    )

    out_path = Path(args.out) if args.out else (PATHS.outputs / f"{args.dataset}_item_{args.item_id}_{args.method}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Dict, Any

from tqdm import tqdm

from review_summarizer.data import load_item_corpus, load_opinosis
from review_summarizer.pipeline import ReviewSummarizationPipeline, PipelineConfig
from review_summarizer.evaluation import compute_rouge, compute_bertscore


def mean(vals):
    return sum(vals) / max(1, len(vals))


def main():
    p = argparse.ArgumentParser(description="Evaluate summarization on Opinosis")
    p.add_argument("--method", choices=["hf", "textrank"], default="textrank", help="Summarization method")
    p.add_argument("--max_items", type=int, default=51, help="How many items to evaluate (<=51 for Opinosis)")
    p.add_argument(
        "--metrics",
        choices=["rouge", "bertscore", "both"],
        default="both",
        help="Which metrics to compute",
    )
    p.add_argument("--bertscore_lang", type=str, default="en", help="BERTScore language code (default: en)")
    p.add_argument(
        "--bertscore_model_type",
        type=str,
        default=None,
        help="Optional BERTScore model_type. Default uses auto for given lang.",
    )
    p.add_argument(
        "--no_rescale_with_baseline",
        action="store_true",
        help="Disable BERTScore rescale_with_baseline (default: enabled)",
    )
    args = p.parse_args()

    df = load_item_corpus("opinosis").head(args.max_items)
    gold = {it.item_id: it.gold_summaries for it in load_opinosis()}

    pipe = ReviewSummarizationPipeline(PipelineConfig(method=args.method))

    rouge1, rouge2, rougel = [], [], []
    b_p, b_r, b_f1 = [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        item_id = int(row["item_id"])
        title = str(row.get("title", ""))
        text = str(row["text"])
        refs = gold.get(item_id, [])

        pred = pipe.summarize_item(text=text, title=title, item_id=item_id)["short_summary"]

        if args.metrics in ("rouge", "both"):
            rr = compute_rouge(pred, refs)
            rouge1.append(rr.rouge1_f)
            rouge2.append(rr.rouge2_f)
            rougel.append(rr.rougel_f)

        if args.metrics in ("bertscore", "both"):
            br = compute_bertscore(
                pred,
                refs,
                lang=args.bertscore_lang,
                model_type=args.bertscore_model_type,
                rescale_with_baseline=(not args.no_rescale_with_baseline),
            )
            b_p.append(br.precision)
            b_r.append(br.recall)
            b_f1.append(br.f1)

    print(f"Dataset: opinosis | items: {len(df)} | method: {args.method}")

    if args.metrics in ("rouge", "both"):
        print("\nROUGE (F1):")
        print(f"  ROUGE-1: {mean(rouge1):.4f}")
        print(f"  ROUGE-2: {mean(rouge2):.4f}")
        print(f"  ROUGE-L: {mean(rougel):.4f}")

    if args.metrics in ("bertscore", "both"):
        print("\nBERTScore:")
        print(f"  Precision: {mean(b_p):.4f}")
        print(f"  Recall:    {mean(b_r):.4f}")
        print(f"  F1:        {mean(b_f1):.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()

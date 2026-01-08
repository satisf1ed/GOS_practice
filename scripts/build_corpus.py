#!/usr/bin/env python
from __future__ import annotations

import argparse
from review_summarizer.data import build_item_corpus_opinosis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["opinosis"], default="opinosis")
    p.add_argument("--max_sents_per_item", type=int, default=500)
    args = p.parse_args()

    if args.dataset == "opinosis":
        out = build_item_corpus_opinosis(max_sents_per_item=args.max_sents_per_item)
        print("Saved:", out)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from review_summarizer.data import download_opinosis_to_disk
from review_summarizer.settings import PATHS


def download_amazon_fine_food():
    raw = PATHS.data_raw
    raw.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", "snap/amazon-fine-food-reviews", "-p", str(raw), "--unzip"]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    print("Done. Files are in", raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["opinosis", "amazon_fine_food"], default="opinosis")
    args = p.parse_args()

    if args.dataset == "opinosis":
        out = download_opinosis_to_disk()
        print("Saved:", out)
    else:
        raise ValueError(args.dataset)


if __name__ == "__main__":
    main()

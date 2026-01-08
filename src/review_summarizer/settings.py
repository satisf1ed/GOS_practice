from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Paths:
    project_root: Path = Path(__file__).resolve().parents[2]
    data_raw: Path = project_root / "data" / "raw"
    data_processed: Path = project_root / "data" / "processed"
    outputs: Path = project_root / "outputs"


@dataclass(frozen=True)
class ModelConfig:
    # default abstractive summarization model
    summarization_model_name: str = os.getenv("SUM_MODEL_NAME", "sshleifer/distilbart-cnn-12-6")
    # optional sentiment classifier
    max_input_tokens: int = int(os.getenv("SUM_MAX_INPUT_TOKENS", "1024"))
    device: str = os.getenv("DEVICE", "cpu")


PATHS = Paths()
MODEL = ModelConfig()

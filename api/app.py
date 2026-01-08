from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Literal

from review_summarizer.data import load_item_corpus
from review_summarizer.pipeline import ReviewSummarizationPipeline, PipelineConfig, SentimentConfig


app = FastAPI(title="Review Summarizer API", version="0.1.0")


class SummarizeRequest(BaseModel):
    text: str
    title: str = ""
    method: Literal["hf", "textrank"] = "hf"

    sentiment_enabled: bool = False
    path_to_sentiment_model: Optional[str] = None
    sentiment_device: Literal["cpu", "cuda"] = "cpu"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/datasets/opinosis/items")
def list_items(limit: int = 20, offset: int = 0):
    df = load_item_corpus("opinosis")
    out = df[["item_id", "title", "n_sents"]].iloc[offset : offset + limit].to_dict(orient="records")
    return {"items": out, "total": int(df.shape[0])}


@app.get("/datasets/opinosis/items/{item_id}/summary")
def summarize_item(
    item_id: int,
    method: Literal["hf", "textrank"] = "hf",
    sentiment_enabled: bool = False,
    path_to_sentiment_model: Optional[str] = None,
    sentiment_device: Literal["cpu", "cuda"] = "cpu",
):
    df = load_item_corpus("opinosis")
    if item_id not in set(df["item_id"].tolist()):
        raise HTTPException(status_code=404, detail="item_id not found")
    row = df[df["item_id"] == item_id].iloc[0]

    sent_cfg = SentimentConfig(
        enabled=bool(sentiment_enabled),
        sentiment_model_path=path_to_sentiment_model or SentimentConfig().sentiment_model_path,
        device=sentiment_device,
    )
    cfg = PipelineConfig(method=method, sentiment=sent_cfg)

    pipe = ReviewSummarizationPipeline(cfg)
    return pipe.summarize_item(text=str(row["text"]), title=str(row["title"]), item_id=int(row["item_id"]))


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    sent_cfg = SentimentConfig(
        enabled=bool(req.sentiment_enabled),
        sentiment_model_path=req.path_to_sentiment_model or SentimentConfig().sentiment_model_path,
        device=req.sentiment_device,
    )
    cfg = PipelineConfig(method=req.method, sentiment=sent_cfg)

    pipe = ReviewSummarizationPipeline(cfg)
    return pipe.summarize_item(text=req.text, title=req.title, item_id=None)

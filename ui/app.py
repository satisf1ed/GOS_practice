from __future__ import annotations

import json
import requests
import streamlit as st

st.set_page_config(page_title="Review Summarizer Demo", layout="centered")

API = st.sidebar.text_input("API base URL", value="http://localhost:8000")
method = st.sidebar.selectbox("Summarization method", ["hf", "textrank"], index=0)
sentiment_enabled = st.sidebar.checkbox("Enable sentiment", value=False)
sentiment_path = st.sidebar.text_input(
    "Sentiment checkpoint path",
    value="bert-mini-amazon-polarity/checkpoint-2346",
    help="Local path on the machine running the API (not Streamlit browser).",
)
sentiment_device = st.sidebar.selectbox("Sentiment device", ["cpu", "cuda"], index=0)

st.title("Review Summarizer Demo")
st.caption("Суммаризация отзывов по объекту (Opinosis) или по произвольному тексту.")

tab1, tab2 = st.tabs(["Opinosis item", "Custom text"])

with tab1:
    st.subheader("Выбери item из Opinosis")
    limit = st.number_input("List size", min_value=5, max_value=51, value=20)
    r = requests.get(f"{API}/datasets/opinosis/items", params={"limit": int(limit), "offset": 0})
    if r.status_code != 200:
        st.error(f"API error: {r.status_code} {r.text}")
    else:
        items = r.json()["items"]
        options = {f'{it["item_id"]}: {it["title"]} (n_sents={it["n_sents"]})': it["item_id"] for it in items}
        choice = st.selectbox("Item", list(options.keys()))
        item_id = options[choice]
        if st.button("Summarize item"):
            rr = requests.get(
                f"{API}/datasets/opinosis/items/{item_id}/summary",
                params={
                    "method": method,
                    "sentiment_enabled": sentiment_enabled,
                    "path_to_sentiment_model": sentiment_path if sentiment_enabled else "",
                    "sentiment_device": sentiment_device,
                },
            )
            st.write(rr.status_code, rr.text if rr.status_code != 200 else "")
            if rr.status_code == 200:
                data = rr.json()
                st.success("Done")
                st.json(data)

with tab2:
    st.subheader("Вставь текст отзывов (или один большой отзыв)")
    title = st.text_input("Title", value="")
    text = st.text_area("Text", height=220, placeholder="Paste reviews here...")
    if st.button("Summarize text"):
        rr = requests.post(
            f"{API}/summarize",
            json={
                "text": text,
                "title": title,
                "method": method,
                "sentiment_enabled": sentiment_enabled,
                "path_to_sentiment_model": sentiment_path if sentiment_enabled else None,
                "sentiment_device": sentiment_device,
            },
        )
        if rr.status_code != 200:
            st.error(f"API error: {rr.status_code} {rr.text}")
        else:
            st.json(rr.json())

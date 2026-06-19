import streamlit as st
from transformers import pipeline


@st.cache_resource
def load_model():

    model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    return model


sentiment = load_model()


st.title("AI Sentiment Analysis")

st.write(
    "Analyze the sentiment of any text using Hugging Face Transformer"
)


text = st.text_area("Enter your review")


if st.button("Analyze"):

    if text:

        result = sentiment(text)[0]

        st.write("Sentiment:", result["label"])

        st.write(
            "Confidence:",
            round(result["score"] * 100, 2),
            "%"
        )

    else:

        st.warning("Please enter text")
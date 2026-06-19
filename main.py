import os

os.environ["HF_HOME"] = "D:/huggingface_cache"

from transformers import pipeline


sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)


text = input("Enter your review: ")


result = sentiment(text)[0]


label = result["label"]
score = result["score"]


print("Sentiment:", label)
print("Confidence:", round(score * 100, 2), "%")
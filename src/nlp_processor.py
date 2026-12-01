import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"@\w+|#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def rating_to_label(rating):
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def main():
    reviews = pd.read_csv("data/raw_reviews.csv")
    reviews["Cleaned_Review"] = reviews["Review"].apply(clean_text)
    reviews["True_Label"] = reviews["Rating"].apply(rating_to_label)

    texts = reviews["Cleaned_Review"]
    labels = reviews["True_Label"]
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.25, stratify=labels, random_state=42
    )

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(class_weight="balanced"),
    )
    model.fit(train_texts, train_labels)

    print("Performance on held-out reviews:")
    print(classification_report(test_labels, model.predict(test_texts), zero_division=0))

    reviews["ML_Predicted_Label"] = model.predict(texts)
    reviews.to_csv("data/processed_reviews.csv", index=False)
    print("Data saved to data/processed_reviews.csv")


if __name__ == "__main__":
    main()
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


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

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    features = vectorizer.fit_transform(reviews["Cleaned_Review"])

    model = LogisticRegression(class_weight="balanced")
    model.fit(features, reviews["True_Label"])
    reviews["ML_Predicted_Label"] = model.predict(features)

    print(
        classification_report(
            reviews["True_Label"],
            reviews["ML_Predicted_Label"],
            zero_division=0,
        )
    )

    reviews.to_csv("data/processed_reviews.csv", index=False)
    print(reviews)
    print("Data saved to data/processed_reviews.csv!")


if __name__ == "__main__":
    main()
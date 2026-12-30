from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Relative to this file, so it works on any computer.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "clean_news.csv"

df = pd.read_csv(DATA_PATH).fillna("")
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
# The text column already begins with the title.
doc_matrix = vectorizer.fit_transform(df["text"])


def search_tfidf(query, top_k=5):
    # Higher cosine similarity means a closer word match.
    scores = cosine_similarity(vectorizer.transform([query]), doc_matrix)[0]
    top_indices = (-scores).argsort(kind="stable")[:top_k]

    return [
        {
            "title": df["title"].iloc[i],
            "preview": df["text"].iloc[i][:200],
            "category": df["category"].iloc[i],
            "score": float(scores[i]),
            "url": df["url"].iloc[i],
        }
        for i in top_indices
    ]


if __name__ == "__main__":
    for hit in search_tfidf(input("Search query: ")):
        print(f"{hit['score']:.4f}  {hit['title']}")

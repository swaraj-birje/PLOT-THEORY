import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

CLEANED_PATH = 'news_clean.csv'
df = pd.read_csv(CLEANED_PATH).fillna("")  # made by data_cleaning.py

vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(df["model_input"])

# Use this function to get matching articles based on TF-IDF. Use max_articles to specify how many articles to return at max.
# Returns number of articles found and a df of the matching articles.
def get_articles_tfidf(query, max_articles=5, verbose=False):
    q = vectorizer.transform([query])
    # rows already have length 1, so the dot product is the cosine similarity
    scores = np.asarray((matrix @ q.T).todense()).ravel()
    top = [i for i in np.argsort(-scores)[:max_articles] if scores[i] > 0]
    if not top:
        if verbose:
            print("No matching articles.")
        return 0, df.iloc[[]]
    for i in top:
        r = df.iloc[i]
        if verbose:
            print(f"\n{scores[i]:.3f} [{r['category']}] {r['title']}")
            print(r["text"])
    return len(top), df.iloc[top]


if __name__ == "__main__":
    while query := input("\nQuery (press Enter to quit): ").strip():
        no_articles, articles = get_articles_tfidf(query, verbose=True)    
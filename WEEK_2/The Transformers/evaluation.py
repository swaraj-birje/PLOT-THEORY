"""TF-IDF vs transformer retrieval, evaluated with Precision@5.

python evaluation.py pool    -> writes evaluation.csv; fill 'relevant' with 1 or 0
python evaluation.py score   -> prints Precision@5
"""
import sys

import pandas as pd

K = 5
EVALUATION = "evaluation.csv"

# (type, query)
QUERIES = [
    ("keyword", "who is running in the presidential election"),
    ("keyword", "what happens if I don't have health insurance"),
    ("keyword", "latest supreme court case on people's rights"),
    ("keyword", "fall fashion ideas for this season"),
    ("keyword", "best travel destinations to visit this year"),
    ("keyword", "celebrity red carpet dresses and outfits"),
    ("paraphrase", "how can I calm my mind when life gets overwhelming"),
    ("paraphrase", "easy ways to shed some extra pounds"),
    ("paraphrase", "which famous couples have split up recently"),
    ("paraphrase", "how to see the world without spending a fortune"),
    ("paraphrase", "which singers are putting out fresh songs"),
    ("paraphrase", "lawmakers fighting over who gets medical coverage"),
    ("broad", "what is going on in politics these days"),
    ("broad", "ideas for planning my next trip"),
    ("broad", "what's new in movies, TV and celebrity news"),
    ("ambiguous", "what happened in court this week"),
    ("ambiguous", "news about the race"),
    ("ambiguous", "what is the big star doing now"),
]


def pool():
    from tfidf import df, get_articles_tfidf
    from transformer_retrieval import get_articles_transformers

    rows = []
    for qid, (qtype, query) in enumerate(QUERIES, start=1):
        found = get_articles_tfidf(query, K)  # None when nothing matches
        tfidf = set() if found is None else set(df.index.get_indexer(found[1].index))
        transformer = set(get_articles_transformers(query, K))

        for i in sorted(tfidf | transformer):
            method = "both" if i in tfidf and i in transformer else \
                     "tfidf" if i in tfidf else "transformer"
            rows.append({"qid": qid, "type": qtype, "query": query, "method": method,
                         "title": df["title"].iloc[i], "text": df["text"].iloc[i],
                         "relevant": ""})

    pd.DataFrame(rows).to_csv(EVALUATION, index=False, encoding="utf-8-sig")


def score():
    data = pd.read_csv(EVALUATION, encoding="utf-8-sig")
    assert data["relevant"].isin([0, 1]).all(), "Fill every 'relevant' cell with 1 or 0."

    results = data[["qid", "type", "query"]].drop_duplicates().set_index("qid")
    for method in ["tfidf", "transformer"]:
        mine = data[data["method"].isin([method, "both"])]
        results[method] = mine.groupby("qid")["relevant"].sum() / K
    results = results.fillna(0)
    scores = results[["tfidf", "transformer"]]

    print(results.to_string())
    print("\nMean by query type\n", scores.groupby(results["type"]).mean().round(3))
    print("\nOverall mean\n", scores.mean().round(3).to_string(), sep="")


if __name__ == "__main__":
    {"pool": pool, "score": score}[sys.argv[1]]()


from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from src.embedder import encode_texts


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "clean_news.csv"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.npy"


@lru_cache(maxsize=1)
def load_data():
    """Load the news dataset and precomputed embeddings."""

    df = pd.read_csv(DATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    if df.empty:
        raise ValueError("News dataset is empty.")

    required_columns = {"title", "text", "category", "url"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset is missing required columns.")

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if embeddings.shape[0] != len(df):
        raise ValueError("CSV and embedding row counts do not match.")

    if embeddings.shape[1] != 384:
        raise ValueError("Expected 384-dimensional embeddings.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    return df, embeddings


def cosine_similarity(query_vector, document_vectors):
    """Calculate cosine similarity between a query and all documents."""

    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_vectors, axis=1)

    denominator = document_norms * query_norm + 1e-9

    scores = np.dot(document_vectors, query_vector) / denominator

    return scores


def search_semantic(query, top_k=5):
    """Search news articles using Transformer semantic embeddings."""

    # Validate query
    if not isinstance(query, str) or not query.strip():
        return []

    # Validate top_k
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        return []

    # Load dataset and embeddings
    df, embeddings = load_data()

    # Encode search query
    query_vector = encode_texts(query).reshape(-1)

    if query_vector.shape[0] != embeddings.shape[1]:
        raise ValueError("Query and document embedding dimensions do not match.")

    # Calculate similarity scores
    scores = cosine_similarity(query_vector, embeddings)

    # Get top matching article indices
    top_indices = np.argsort(scores)[::-1][:top_k]

    # Format results
    results = []

    for idx in top_indices:
        article = df.iloc[idx]

        results.append({
            "title": str(article["title"]),
            "preview": str(article["text"])[:200],
            "category": str(article["category"]),
            "score": float(scores[idx]),
            "url": str(article["url"])
        })

    return results

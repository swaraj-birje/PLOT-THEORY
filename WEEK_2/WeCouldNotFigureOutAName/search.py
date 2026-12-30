import numpy as np
import re
from nltk.corpus import stopwords
from collections import Counter
import pandas as pd

STOP_WORDS = set(stopwords.words('english'))
vocab = np.load('vocab.npy', allow_pickle = True).item()
tfidf_matrix = np.load('tfidf_matrix.npy')
article_embeddings_normalized = np.load('article_embeddings.npy')
df = pd.read_csv("articles.csv")
idf = np.load('idf.npy')

def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 1]

def vectorize(tokens):
    vec = np.zeros(len(vocab), dtype=np.float32)
    for word, count in Counter(tokens).items():
        if word in vocab:          # ignore unseen query words
            vec[vocab[word]] = (1 + np.log(count)) * idf[vocab[word]]
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def tfidf_search(query, k=5):
    scores = tfidf_matrix @ vectorize(tokenize(query))
    top = [i for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]
    return df.iloc[top][["id", "Title", "Category","Text", "Link"]].assign(Score=scores[top])

def semantic_search(query, k=5):

    query_embedding = encode_query(query)

    query_norm = np.linalg.norm(query_embedding)
    query_embedding = query_embedding / max(query_norm, 1e-12)

    scores = (article_embeddings_normalized @ query_embedding.T).flatten()

    top_indices = np.argsort(scores)[::-1][:k]

    results = df.iloc[top_indices][["id", "Title", "Category", "Link", "Text"]]
    results["Score"] = scores[top_indices]

    return results.reset_index(drop=True)

from prepare_embeddings import tokenizer, device, mean_pooling, model
import torch

def encode_query(query):
    inputs = tokenizer(
        query,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    query_embedding = mean_pooling(
        outputs.last_hidden_state,
        inputs["attention_mask"]
    )

    return query_embedding.cpu().numpy()

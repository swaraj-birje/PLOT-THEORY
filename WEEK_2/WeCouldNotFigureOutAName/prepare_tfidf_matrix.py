import re
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from collections import Counter

df = pd.read_csv("articles.csv")
nltk.download('stopwords')
STOP_WORDS = set(stopwords.words('english'))

def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 1]

docs = [tokenize(t) for t in df["Text"]]
words = sorted({w for doc in docs for w in doc})
vocab = {w: i for i, w in enumerate(words)}

doc_freq = Counter(w for doc in docs for w in set(doc))
N = len(docs)
idf = np.array([np.log((1 + N) / (1 + doc_freq[w])) + 1 for w in words])
def vectorize(tokens):
    vec = np.zeros(len(vocab), dtype=np.float32)
    for word, count in Counter(tokens).items():
        if word in vocab:         
            vec[vocab[word]] = (1 + np.log(count)) * idf[vocab[word]]
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

tfidf_matrix = np.array([vectorize(doc) for doc in docs])

np.save("tfidf_matrix.npy", tfidf_matrix)
np.save('vocab.npy', vocab)
np.save('idf.npy', idf)

print(tfidf_matrix.shape, tfidf_matrix.dtype)

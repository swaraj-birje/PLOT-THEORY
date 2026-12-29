from transformers import AutoTokenizer, AutoModel
import torch

model_name = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

model.eval()

import numpy as np
import pandas as pd

embeddings=torch.load("embeddings.pt")
article_vectors = embeddings.detach().numpy()
article_norms =np.linalg.norm(article_vectors, axis=1)
df = pd.read_csv("news_clean.csv").fillna("")

def get_articles_transformers(query, max=5):
    query_tokens=tokenizer(query, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        query_output=model(**query_tokens)
    query_hs = query_output.last_hidden_state
    query_mask=query_tokens["attention_mask"].unsqueeze(-1)
    query_mask=query_mask.to(query_hs.dtype)
    pooled_query=(query_hs * query_mask).sum(dim=1)
    mean_pooled_query=pooled_query/query_mask.sum(dim=1).clamp(min=1)

    query_vector = mean_pooled_query.detach().numpy().ravel()
    query_norm = np.linalg.norm(query_vector)

    denominator = article_norms*query_norm
    scores = (article_vectors@query_vector)/np.maximum(denominator, 1e-12)

    top_indices = np.argsort(scores)[-max:][::-1]
    return top_indices

if __name__ == "__main__":
    while query:=input("Enter your query: "):
        for index, i in enumerate(get_articles_transformers(query), start=1):
            print(f"{index}. {df["title"].iloc[i]}")
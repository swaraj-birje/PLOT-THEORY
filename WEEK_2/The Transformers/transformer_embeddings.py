import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModel

df = pd.read_csv("news_clean.csv")

articles = df["model_input"].tolist()

print(df.shape)
print(df.columns)
print(articles[0])

model_name = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 256

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

model.eval()

sample_tokens = tokenizer(
    articles[:2],
    padding=True,
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

print("Sample article:")
print(articles[0])

print("\nToken IDs:")
print(sample_tokens["input_ids"])

print("\nAttention mask:")
print(sample_tokens["attention_mask"])

print("\nTokens:")
print(tokenizer.convert_ids_to_tokens(
    sample_tokens["input_ids"][0].tolist()
))

with torch.no_grad():
    sample_output = model(**sample_tokens)

hidden_states = sample_output.last_hidden_state

print("Last hidden-state shape:")
print(hidden_states.shape)

def mean_pooling(hidden_states, attention_mask):

    mask = attention_mask.unsqueeze(-1)
    mask = mask.to(hidden_states.dtype)

    pooled = (hidden_states * mask).sum(dim=1)

    embeddings = pooled / mask.sum(dim=1).clamp(min=1)

    return embeddings

sample_embeddings = mean_pooling(
    hidden_states,
    sample_tokens["attention_mask"]
)

print("Final embedding shape:")
print(sample_embeddings.shape)

def encode(texts, batch_size=16):

    if isinstance(texts, str):
        texts = [texts]

    all_embeddings = []

    for i in range(0, len(texts), batch_size):

        batch = texts[i:i + batch_size]

        tokens = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        with torch.no_grad():

            output = model(**tokens)

            embeddings = mean_pooling(
                output.last_hidden_state,
                tokens["attention_mask"]
            )

        all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)

embeddings = encode(articles)

print("Number of articles:", len(articles))
print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)

torch.save(embeddings, "embeddings.pt")

loaded = torch.load(
    "embeddings.pt",
    map_location="cpu",
    weights_only=True
)

assert loaded.shape == (len(df), 384)
assert torch.isfinite(loaded).all()
assert (torch.norm(loaded, dim=1) > 0).all()

print("All checks passed!")

token_lengths = [
    len(tokenizer.encode(text, truncation=False))
    for text in articles
]

print("Maximum token length:", max(token_lengths))
print("Average token length:", np.mean(token_lengths))

print("Articles exceeding token limit:",
      sum(length > MAX_LENGTH
          for length in token_lengths))
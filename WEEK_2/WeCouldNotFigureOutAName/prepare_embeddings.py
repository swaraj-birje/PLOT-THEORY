import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel

# Load the cleaned CSV from Step 1
df = pd.read_csv("articles.csv")

# pretrained Transformer encoder from Hugging Face
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

# Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

def mean_pooling(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()         
    sum_embeddings = torch.sum(hidden_states * mask, dim=1)  
    token_count = mask.sum(dim=1)                        
    return sum_embeddings / token_count   

if __name__ == "__main__":
    print("Total articles:", len(df))

    print("Running on:", device)

    sample = df["Text"].iloc[0]
    print("Sample article:\n", sample)

    # Convert text to token IDs and attention mask
    inputs = tokenizer(sample, return_tensors="pt", truncation=True, max_length=256)
    print("\nToken IDs:", inputs["input_ids"])
    print("Attention Mask:", inputs["attention_mask"])

    # Run the model (no_grad saves memory because we are not training)
    with torch.no_grad():
        outputs = model(**inputs.to(device))

    hidden_states = outputs.last_hidden_state
    print("\nHidden state shape (articles, tokens, dimensions):", hidden_states.shape)

    # Test it on our 1 sample article
    sample_vector = mean_pooling(hidden_states, inputs["attention_mask"])
    print("Final embedding shape for 1 article:", sample_vector.shape)

    texts = df["Text"].tolist()

    all_ids = tokenizer(texts, truncation=False)["input_ids"]
    lengths = [len(ids) for ids in all_ids]
    print("Longest:", max(lengths), "tokens | truncated:",
          sum(n > 256 for n in lengths), "of", len(lengths))
    
    all_embeddings = []
    batch_size = 64

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # Tokenize the batch
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        ).to(device)

        # Get model outputs & pool into one vector per article
        with torch.no_grad():
            outputs = model(**encoded)
            vectors = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])

        # Move back to CPU and save as NumPy array
        all_embeddings.append(vectors.cpu().numpy())

    # Combine all batches into one big table: (3200, 384)
    article_embeddings = np.vstack(all_embeddings)
    print("Shape of all embeddings:", article_embeddings.shape)

    article_norms = np.linalg.norm(article_embeddings, axis=1, keepdims=True)
    article_embeddings_normalized = article_embeddings / np.maximum(article_norms, 1e-12)

    save_path = "article_embeddings.npy"
    np.save(save_path, article_embeddings_normalized)

    print("Saved to:", save_path)

import pandas as pd
import streamlit as st
st.title("Semantic News Search Engine")

CLEANED_PATH = 'news_clean.csv'
df = pd.read_csv(CLEANED_PATH).fillna("") 

tab1, tab2 = st.tabs(["Transformer", "TF-IDF"])

# The all-MiniLM-L6-v2 transformer tokenizer was used and none of the 500 articles exceeded the 256-token limit. So, no text data was lost or needed to be truncated.
import numpy as np
import pandas as pd
with tab1:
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

    query=st.text_input("Enter your query:", key="transformer_query")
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

    top_indices = np.argsort(scores)[-5:][::-1]
    for index, i in enumerate(top_indices, start=1):
        r = df.iloc[i]
        with st.container(border=True):
            st.subheader(f"{index}. [{r['category']}] {r['title']}")
            st.write(r["text"])
            st.caption(f"Cosine similarity: {scores[i]:.4f}")
            st.link_button("Read original article", r["url"])


from sklearn.feature_extraction.text import TfidfVectorizer

 
with tab2:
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
            return None
        if verbose:
            st.success(f"Found {len(top)} matching article(s).")
            for i in top:
                r = df.iloc[i]
                with st.container(border=True):
                    st.subheader(f"[{r['category']}] {r['title']}")
                    st.write(r["text"])
                    st.caption(f"Relevance score: {scores[i]:.3f}")
                    st.link_button("Read original article", r["url"])
        return len(top), df.iloc[top]

    if __name__ == "__main__":
        query = st.text_input("Enter your query:", key="tf-idf query")
        if query.strip():
            result = get_articles_tfidf(query, verbose=True)
            if result is None:
                st.warning("No matching articles found.")


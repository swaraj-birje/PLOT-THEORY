# Plot Theory - Semantic News Search Engine

## Group Name: The Transformers

### Group Members
- Rishabh Gurjar
- Maddepalli Donika
- Swaraj Nitin Birje
- Soundarya Murugaiyan
- Atharv Gupta
- Swarparva Debnath

## Overview
A search engine for news articles that compares two retrieval methods: a TF-IDF baseline and transformer sentence embeddings. A Streamlit app shows the top five results from each.

## Project Files

| File | Purpose |
|---|---|
| `data_cleaning.py` | Cleans the raw dataset and creates `news_clean.csv` |
| `transformer_embeddings.py` | Creates `embeddings.pt` from `news_clean.csv` |
| `tfidf.py` | TF-IDF retrieval |
| `transformer_retrieval.py` | Transformer retrieval |
| `app.py` | Streamlit app |
| `evaluation.csv` | Queries, retrieved articles and relevance labels |
| `evaluation_report.ipynb` | Scores and failure analysis |
| `news_clean.csv` | Cleaned dataset of 500 articles |
| `embeddings.pt` | Article embeddings |
| `requirements.txt` | Python dependencies |

## Setup

Python 3.12 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The transformer model is downloaded from Hugging Face on first use, so an internet connection is needed.

### Run the app

```bash
streamlit run app.py
```

### Regenerate the data and embeddings (optional)

1. Download the [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) by Rishabh Misra from Kaggle.
2. Place `News_Category_Dataset_v3.json` in the project folder.
3. Run:

```bash
python data_cleaning.py
python transformer_embeddings.py
```

The data cleaning script shows a text-length plot. Close the plot window to let it finish.

### Evaluation

```bash
jupyter notebook evaluation_report.ipynb
```

The notebook reads `evaluation.csv` and shows the queries, relevance labels, scores and failure analysis.

## Methodology

### Data preparation
- Extra whitespace is removed, along with articles missing a headline or description and duplicate articles.
- The five largest categories are kept: Politics, Wellness, Entertainment, Travel, and Style & Beauty.
- 100 articles are sampled from each category (500 in total, random seed 7).
- The headline and short description are joined into one text field. No article exceeds the model's 256-token limit.

### Retrieval
- **TF-IDF:** English stop words are removed. Articles are ranked by cosine similarity, and articles with a score of zero are not returned.
- **Transformer:** `sentence-transformers/all-MiniLM-L6-v2` embeddings with mean pooling, ranked by cosine similarity.

The score shown in the app is the cosine similarity. It is not a probability of relevance, and scores from the two methods are not directly comparable.

### Experiment
- 18 queries: 6 keyword, 6 paraphrase, 3 broad and 3 ambiguous.
- The top five articles from each method are pooled, and each unique article is judged once per query.
- An article is relevant (1) if its title or description answers the query, otherwise 0.
- Precision@5 = relevant articles in the top five / 5.

## Results

| Query type | TF-IDF | Transformer |
|---|---|---|
| Keyword | 0.367 | 0.600 |
| Paraphrase | 0.067 | 0.367 |
| Broad | 0.467 | 0.867 |
| Ambiguous | 0.400 | 0.800 |
| **All queries** | **0.289** | **0.600** |

The transformer performed better overall, with the largest gains on broad and ambiguous queries, followed by paraphrases.

## Limitations
- The dataset is small (500 articles from five categories), so many topics have few or no matching articles.
- Only the headline and short description are searched, not the full article.
- The articles are historical, so words like "latest" or "this week" in a query are not understood as dates.
- TF-IDF cannot match words with the same meaning, such as synonyms.
- The transformer can return articles on the right topic that miss the exact detail asked for.
- Results are always returned by the transformer, even when nothing is relevant.
- The evaluation uses only 18 queries with binary labels, and the queries were revised after pilot rounds.
- Precision@5 ignores ranking order and relevant articles that neither method retrieved.s
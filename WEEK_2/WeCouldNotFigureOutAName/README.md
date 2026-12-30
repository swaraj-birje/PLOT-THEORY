# Semantic News Search Engine

Searches news articles with a query and offers two retrieval methods: a TF-IDF method and a Transformer method.

## Group Name: WeCouldNotFigureOutAName

Group Members:

```
1. Pratham Garg (260782)
2. Kumar Vaibhav (260551)
3. ⁠Tanvi M (260579)
4. ⁠Saharsh Shivam (260892)
5. ⁠Mridul Tiwari (260644)
⁠6. ⁠Roshan Kumar Mandal (260877)
```

## Files

```
News_Category_Dataset_v3.json  
README.md 
prepare_articles.py     
prepare_embeddings.py 
prepare_tfidf_matrix.py
search.py
app.py
new_labels_filled.csv
report.ipynb
requirements.txt
```
## Setup

1. Install the dependencies: `pip install -r requirements.txt`


## Run 

```
python prepare_articles.py        
python prepare_embeddings.py     
python prepare_tfidf_matrix.py   
streamlit run app.py
```
> Note: Use `python3` instead of `python` if the `python` command isn't found.

## Methodology

Dataset used: News Category Dataset by Rishabh Misra (https://www.kaggle.com/datasets/rmisra/news-category-dataset).

**Preprocessing:** The articles are first preprocessed and saved as a .csv file. The preprocessed database has 3200 articles, 400 for each of the 8 categories: POLITICS, TRAVEL, BUSINESS, SCIENCE, SPORTS, TECH, ENTERTAINMENT, FOOD & DRINK.

**Generation of Embeddings:** Using the open-source transformers model: `sentence-transformers/all-MiniLM-L6-v2` the embeddings are generated from the preprocessed articles using attention-mask-aware mean-pooling. Each final embedding has 384 dimensions.

**Generation of TF-IDF Matrix:** From the preprocessed articles TF-IDF implementation is done and thereby generating the TF-IDF matrix.

**Streamlit Implementation:** A streamlit interface is built using the search retrieval methods. Based on an input query and chosen retrieval method by the user it gives 5 articles related to the query along with their similarity scores.

**Evaluation:** As reported in `report.ipynb`, 21 queries were tested on the model to attain the following results:

| Method | Mean Precision@5 |
|---|---|
| TF-IDF | 0.40 |
| Transformer | 0.69 |

## Limitations
1. If necessary, the articles and query are truncated so that they have a maximum of 256 tokens.
2. TF-IDF can return fewer than 5 results, because it drops articles that share no words with the query.
3. Only headlines and short previews are used for comparison with the query.
4. Only 8 categories of the articles were kept to lower computational cost.


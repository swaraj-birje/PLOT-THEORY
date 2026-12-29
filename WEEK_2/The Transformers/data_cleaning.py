import pandas as pd

FILE_PATH = 'News_Category_Dataset_v3.json'
df = pd.read_json(FILE_PATH, lines=True)

print('Shape:', df.shape)
print('Columns:', list(df.columns))
print(df.isna().sum())

# removing multiple whitespaces
import re
def clean_text(text):
    return re.sub(r'\s+', ' ', text).strip()

for col in ['headline', 'short_description', 'link']:
    df[col] = df[col].apply(clean_text)

# removing empty and duplicate fields
for col in ['headline', 'short_description', 'category', 'link']:
    empty = (df[col].str.strip() == '').sum()
    print(col, 'empty:', empty)

print('duplicate links:', df.duplicated(subset='link').sum())
print('duplicate text:', df.duplicated(subset=['headline', 'short_description']).sum())

df = df[(df['headline'] != '') & (df['short_description'] != '')]
df = df.drop_duplicates(subset='link')
df = df.drop_duplicates(subset=['headline', 'short_description'])
print('New length of df:', len(df))

# choosing categories
top5 = df['category'].value_counts().head(5)
print(top5)
categories = top5.index.tolist()
df = df[df['category'].isin(categories)]

N_PER_CATEGORY = 100

sample_df = df.groupby('category').sample(n=N_PER_CATEGORY, random_state=7)
sample_df = sample_df.reset_index(drop=True)
print(sample_df['category'].value_counts())
# 5 categories with 100 articles each chosen

sample_df = sample_df.rename(columns={
    'headline': 'title',
    'short_description': 'text',
    'link': 'url'})
sample_df = sample_df[["title", "text", "category", "url"]]
sample_df["model_input"] = sample_df["title"] + ". " + sample_df["text"]
sample_df.to_csv("news_clean.csv", index=False)
print(sample_df.shape)
print(sample_df.head(3))

# final dataset size
print('final size:', len(sample_df))
# category distribution
print(sample_df["category"].value_counts())
# text-length distribution
sample2 = sample_df.copy()
sample2['word_count'] = sample2['model_input'].str.split().str.len()
print(sample2['word_count'])
# plotting this distribution
import matplotlib.pyplot as plt
plt.hist(sample2['word_count'], bins = 40)
plt.title("Text length distribution")
plt.xlabel("Words per article")
plt.ylabel("Number of articles")
plt.tight_layout()
plt.show()

# Transformer tokenizer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
MAX_TOKENS = 256
tokenized = tokenizer(sample_df['model_input'].tolist(), truncation = False)
print(pd.DataFrame(dict(tokenized)).head(3))
sample2['token_count'] = [len(id) for id in tokenized['input_ids']]
print(sample2["token_count"].describe())
print('over limit:', (sample2['token_count']>MAX_TOKENS).sum())

# The all-MiniLM-L6-v2 transformer tokenizer was used and none of the 500 articles exceeded the 256-token limit. So, no text data was lost or needed to be truncated
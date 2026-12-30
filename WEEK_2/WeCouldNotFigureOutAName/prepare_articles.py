import pandas as pd
dataset = 'News_Category_Dataset_v3.json'

#Reading database
df = pd.read_json(dataset, lines=True)
df = df.drop(columns = ["authors", "date"])
df = df.rename(columns = {"link": "Link", "headline": "Title",
                    "category": "Category", "short_description": "Text"})
df = df.reindex(columns = ["Title", "Category", "Text", "Link"])
print(f"Initial dataset size: {df.shape[0]}")

#Handling missing data
df = df.replace(r"^\s*$", pd.NA, regex=True)
df = df.dropna(subset=["Title", "Category", "Text"])
print(f"After dropping missing text, categories and title: {df.shape[0]}")

#Handling duplicates
df["lower_title"] = df["Title"].str.lower().str.strip()
df = df.drop_duplicates(subset="Link")
df = df.drop_duplicates(subset="lower_title")
df = df.drop(columns = ["lower_title"])
print(f"After dropping duplicates: {df.shape[0]}")

#Selecting categories
categories = ["POLITICS", "TRAVEL", "BUSINESS", "SCIENCE",
            "SPORTS", "TECH", "ENTERTAINMENT", "FOOD & DRINK"]
df = df[df["Category"].isin(categories)]
print(f"After selecting categories: {df.shape[0]}")

#Removing really short or junk articles
df["Text"] = df["Title"].str.strip() + ". " + df["Text"].str.strip()
df = df[(df["Text"].str.split().str.len() >= 25)]
print(f"After removing junk articles: {df.shape[0]}")

#Sampling 400 articles for each category
df = df.groupby("Category").sample(n=400, random_state=42).reset_index(drop=True)
print(f"After sampling out 400 articles for each category: {df.shape[0]}")

#Writing to csv
df["id"] = range(len(df))
df = df.reindex(columns = ["id", "Title", "Category", "Text", "Link"])
output = 'articles.csv'
df.to_csv(output, index=False)

#Dataset statistics
print(f"Final dataset size is {df.shape[0]}")
print("Category distribution:\n")
print(df["Category"].value_counts())
print("Text-length distribution:\n")
print(df["Text"].str.split().str.len().describe())
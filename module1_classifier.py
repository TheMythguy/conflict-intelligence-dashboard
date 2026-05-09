import os
os.environ["HF_HOME"] = "D:/hf_cache"
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tqdm import tqdm

print("Loading dataset...")

df = pd.read_csv("data/clean_data.csv")

# Remove missing rows
df = df.dropna(subset=['clean_text'])

# Use only smaller sample first
df = df.head(10000)

X = df['clean_text']
y = df['hatespeech']

print("Vectorizing text...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X_vec = vectorizer.fit_transform(X)

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X_vec,
    y,
    test_size=0.2,
    random_state=42
)

print("Training classifier...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Evaluating model...")

preds = model.predict(X_test)

print(classification_report(y_test, preds))

print("Generating predictions for full dataset...")

full_preds = model.predict(X_vec)
full_probs = model.predict_proba(X_vec)[:, 1]

df['hate_label'] = full_preds
df['hostility_score'] = full_probs
df['is_hostile'] = df['hostility_score'] > 0.12

df.to_csv("data/classified_data.csv", index=False)

print("\nDone.")
print(df[['clean_text', 'is_hostile', 'hostility_score']].head())
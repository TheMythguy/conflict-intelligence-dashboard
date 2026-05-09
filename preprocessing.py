from datasets import load_dataset
import pandas as pd
import re

print("Loading dataset...")

ds = load_dataset("ucberkeley-dlab/measuring-hate-speech")

df = ds['train'].to_pandas()

print("Rows loaded:", len(df))

# -----------------------------
# TEXT CLEANING
# -----------------------------

def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z\\s]', ' ', text)
    text = re.sub(r'\\s+', ' ', text)

    return text.strip().lower()

df['clean_text'] = df['text'].apply(clean_text)

# -----------------------------
# COMMUNITY EXTRACTION
# -----------------------------

community_columns = {
    "muslim": "target_religion_muslim",
    "hindu": "target_religion_hindu",
    "christian": "target_religion_christian",
    "jewish": "target_religion_jewish",

    "black": "target_race_black",
    "white": "target_race_white",
    "asian": "target_race_asian",

    "women": "target_gender_women",
    "men": "target_gender_men",

    "gay": "target_sexuality_gay",
    "lesbian": "target_sexuality_lesbian",

    "immigrant": "target_origin_immigrant"
}

def get_primary_community(row):

    for label, column in community_columns.items():

        value = row.get(column)

        if value == 1 or value == True:
            return label

    return "other"

df['community'] = df.apply(get_primary_community, axis=1)

# -----------------------------
# HOSTILITY
# -----------------------------

df['is_hostile'] = df['hatespeech'] >= 0.5
df['hostility_score'] = df['hate_speech_score']

# -----------------------------
# CROSS MENTIONS
# -----------------------------

MENTION_KEYWORDS = [
    "muslim", "hindu", "christian",
    "jewish", "black", "white",
    "gay", "lesbian", "immigrant"
]

def get_mentions(text):

    found = []

    for kw in MENTION_KEYWORDS:
        if kw in text:
            found.append(kw)

    return ",".join(found)

df['cross_mentions'] = df['clean_text'].apply(get_mentions)

df['has_cross_mention'] = df['cross_mentions'] != ''

# -----------------------------
# FINAL CLEANING
# -----------------------------

df = df[df['clean_text'].str.strip() != '']

df = df[df['clean_text'].str.split().str.len() >= 5]

df = df.drop_duplicates(subset=['clean_text'])

df = df.reset_index(drop=True)

print("Rows after cleaning:", len(df))

print("\nTop communities:")
print(df['community'].value_counts().head(20))

# -----------------------------
# SAVE
# -----------------------------

df.to_csv("data/clean_data.csv", index=False)

print("\nSaved:")
print("data/clean_data.csv")
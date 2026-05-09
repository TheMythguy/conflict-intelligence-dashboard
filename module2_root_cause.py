import pandas as pd
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

print("Loading classified data...")

df = pd.read_csv("data/classified_data.csv")

# Keep hostile posts only
hostile_df = df[df['is_hostile'] == True]

print("Total hostile posts:", len(hostile_df))

# Reduce size if needed
hostile_df = hostile_df.head(2000)

texts = hostile_df['clean_text'].dropna().tolist()

print("Vectorizing text...")

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X = vectorizer.fit_transform(texts)

print("Running topic clustering...")

NUM_TOPICS = 5

kmeans = KMeans(
    n_clusters=NUM_TOPICS,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

# Assign topic labels
hostile_df = hostile_df.iloc[:len(texts)].copy()
hostile_df['topic'] = kmeans.labels_

# Extract keywords
terms = vectorizer.get_feature_names_out()

topics_dict = {}

print("\nTopics found:\n")

for i in range(NUM_TOPICS):

    center_terms = kmeans.cluster_centers_[i]

    top_indices = center_terms.argsort()[-10:][::-1]

    top_words = [terms[idx] for idx in top_indices]

    topics_dict[str(i)] = top_words

    print(f"Topic {i}:")
    print(", ".join(top_words))
    print()

# Save JSON
with open("data/community_topics.json", "w") as f:
    json.dump(topics_dict, f, indent=2)

# Save hostile posts with topic labels
hostile_df.to_csv("data/hostile_with_topics.csv", index=False)

# Save topic summary CSV
topic_rows = []

for topic_id, words in topics_dict.items():

    topic_rows.append({
        "Topic": topic_id,
        "Keywords": ", ".join(words)
    })

topic_info = pd.DataFrame(topic_rows)

topic_info.to_csv("data/topic_info.csv", index=False)

print("Done.")
print("Generated:")
print("- data/topic_info.csv")
print("- data/hostile_with_topics.csv")
print("- data/community_topics.json")
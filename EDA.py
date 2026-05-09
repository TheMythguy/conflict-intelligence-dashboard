import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Safe path handling ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "clean_data.csv")

df = pd.read_csv(data_path)

# 1. Overall hate vs non-hate distribution
print("Hate vs Non-hate distribution:")
print(df['hatespeech'].value_counts(normalize=True))

# 2. Which target communities appear most in hate speech?
target_cols = ['target_race', 'target_religion',
               'target_nationality', 'target_gender']

hate_only = df[df['hatespeech'] == 1]

for col in target_cols:
    print(f"\nTop values in {col}:")
    print(hate_only[col].value_counts().head(5))

# 3. Distribution of hate speech score
plt.figure(figsize=(10, 4))
sns.histplot(df['hate_speech_score'], bins=50, kde=True)
plt.title("Distribution of Hate Speech Scores")

# Save safely inside data folder
plot_path = os.path.join(BASE_DIR, "data", "eda_score_dist.png")
plt.savefig(plot_path, dpi=150)

# 4. Platform breakdown
print("\nPlatform counts:")
print(df['platform'].value_counts())

# 5. Average hate score per target community
community_hate = df.groupby('target_religion')['hate_speech_score'] \
                   .mean() \
                   .sort_values(ascending=False)

print("\nAvg hate score by religion target:")
print(community_hate)
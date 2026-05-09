from datasets import load_dataset
import pandas as pd

print("Loading dataset from HuggingFace...")

ds = load_dataset(
    "ucberkeley-dlab/measuring-hate-speech"
)

df = ds["train"].to_pandas()

print(f"Dataset shape: {df.shape}")
print(df.columns.tolist())
print(df.head(3))
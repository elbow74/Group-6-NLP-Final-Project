"""Count cuisine tags in Food.com RAW_recipes.csv.

Usage: python count_cuisine_tags.py path/to/RAW_recipes.csv
Download: https://www.kaggle.com/shuyangli94/food-com-recipes-and-user-interactions
"""
import ast
import sys
from collections import Counter

import pandas as pd

df = pd.read_csv(sys.argv[1], usecols=["id", "tags"])
df["tags"] = df["tags"].apply(ast.literal_eval)
print(f"{len(df):,} recipes")

# 1) All tags, so you can spot cuisine names we did not guess.
all_tags = Counter(t for tags in df["tags"] for t in tags)
print(f"{len(all_tags):,} distinct tags. Top 150:")
for t, n in all_tags.most_common(150):
    print(f"  {n:>7,}  {t}")

# 2) Candidate cuisine tags. Edit this list after reading the output above.
CUISINES = [
    "italian", "mexican", "chinese", "indian", "french", "greek", "thai",
    "japanese", "korean", "vietnamese", "spanish", "german", "irish",
    "moroccan", "middle-eastern", "caribbean", "cajun", "creole",
    "southern-united-states", "southwestern-united-states", "tex-mex",
    "russian", "polish", "turkish", "lebanese", "brazilian", "filipino",
    "english", "scandinavian", "african", "hawaiian", "australian",
    "canadian", "south-american", "pennsylvania-dutch",
]
present = {c: all_tags.get(c, 0) for c in CUISINES}
print("\nCandidate cuisine tags (any recipe):")
for c, n in sorted(present.items(), key=lambda x: -x[1]):
    print(f"  {n:>7,}  {c}")

# 3) What survives the proposal's rule: exactly one cuisine tag, >= 500 recipes.
cset = set(CUISINES)
df["cuisines"] = df["tags"].apply(lambda ts: [t for t in ts if t in cset])
single = df[df["cuisines"].str.len() == 1].copy()
single["label"] = single["cuisines"].str[0]
counts = single["label"].value_counts()
kept = counts[counts >= 500]
print(f"\nRecipes with exactly one cuisine tag: {len(single):,}")
print(f"Recipes with 2+ cuisine tags (dropped): {(df['cuisines'].str.len() > 1).sum():,}")
print(f"Cuisines with >= 500 single-tag recipes: {len(kept)}  ({kept.sum():,} recipes)")
print(kept.to_string())

"""Group 6 preprocessing: label Food.com recipes with a cuisine and make the
80/10/10 train/dev/test split.

Input : RAW_recipes.csv from Kaggle "Food.com Recipes and User Interactions"
        (shuyangli94). Columns used: id, name, tags, ingredients, steps.
Output (in OUT_DIR):
  train.csv, dev.csv, test.csv   id, name, label, ingredients, instructions
  label_counts.csv               recipes per cuisine in each split
  check_canadian_australian.csv  20 + 20 random recipes to eyeball by hand
  label_check_100.csv            100 random recipes for the two-judge label check

Kaggle: add the dataset to the notebook, paste this file into a cell, run it.
Command line: python preprocess.py path/to/RAW_recipes.csv [out_dir]
Uses only pandas and scikit-learn.
"""
import ast
import os
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- settings
RAW_PATH = "/kaggle/input/food-com-recipes-and-user-interactions/RAW_recipes.csv"
OUT_DIR = "/kaggle/working/cuisine_data"
# In a notebook sys.argv holds kernel arguments, so only use real .csv paths.
if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
    RAW_PATH = sys.argv[1]
    OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "cuisine_data"

SEED = 42
MIN_RECIPES = 500

# Same candidate list as count_cuisine_tags.py, so counts are comparable.
# Broad region tags (asian, european, north-american, american) are not here,
# so they are ignored.
CUISINES = [
    "italian", "mexican", "chinese", "indian", "french", "greek", "thai",
    "japanese", "korean", "vietnamese", "spanish", "german", "irish",
    "moroccan", "middle-eastern", "caribbean", "cajun", "creole",
    "southern-united-states", "southwestern-united-states", "tex-mex",
    "russian", "polish", "turkish", "lebanese", "brazilian", "filipino",
    "english", "scandinavian", "african", "hawaiian", "australian",
    "canadian", "south-american", "pennsylvania-dutch",
]
# Tags renamed before anything else: cajun and creole become one label.
MERGE = {"cajun": "cajun-creole", "creole": "cajun-creole"}
# Specific tag -> the broad tags it may appear with. If both are present,
# the broad one is dropped and the specific one is kept.
BROADER = {
    "cajun-creole": ["southern-united-states"],
    "tex-mex": ["southwestern-united-states"],
    "lebanese": ["middle-eastern"],
    "turkish": ["middle-eastern"],
    "moroccan": ["african", "middle-eastern"],
    "brazilian": ["south-american"],
}

# Cuisine and place words hidden from the model text (leakage control).
# "turkey" and "brazil" are left out on purpose (turkey meat, brazil nuts).
MASK_WORDS = [
    "italian", "italy", "mexican", "mexico", "chinese", "china", "indian",
    "india", "french", "france", "greek", "greece", "thai", "thailand",
    "japanese", "japan", "korean", "korea", "vietnamese", "vietnam",
    "spanish", "spain", "german", "germany", "irish", "ireland", "moroccan",
    "morocco", "middle eastern", "middle-eastern", "caribbean", "cajun",
    "creole", "louisiana", "southern", "southwestern", "tex-mex", "tex mex",
    "russian", "russia", "polish", "poland", "turkish", "lebanese",
    "lebanon", "brazilian", "filipino", "philippines", "english", "england",
    "british", "scandinavian", "african", "africa", "hawaiian", "hawaii",
    "australian", "australia", "aussie", "canadian", "canada", "american",
    "america", "asian", "european", "pennsylvania dutch", "amish",
]
MASK_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(MASK_WORDS, key=len, reverse=True)) + r")\b"
)


# ---------------------------------------------------------------- labeling
def pick_label(tags):
    """Return the one cuisine for a recipe, or None if it has 0 or 2+."""
    found = {MERGE.get(t, t) for t in tags if t in CUISINES}
    for specific, broads in BROADER.items():
        if specific in found:
            found -= set(broads)
    return found.pop() if len(found) == 1 else None


# ---------------------------------------------------------------- text
def mask(text):
    return MASK_RE.sub(" ", text.lower())


def ingredients_text(items):
    """['Soy Sauce', 'olive oil'] -> 'soy_sauce olive_oil'
    One token per ingredient so multi-word items stay together."""
    out = []
    for item in items:
        words = re.sub(r"[^a-z ]", " ", mask(item)).split()
        if words:
            out.append("_".join(words))
    return " ".join(out)


def instructions_text(steps):
    return re.sub(r"\s+", " ", mask(" . ".join(steps))).strip()


# ---------------------------------------------------------------- main
print(f"Reading {RAW_PATH}")
df = pd.read_csv(RAW_PATH, usecols=["id", "name", "tags", "ingredients", "steps"])
print(f"{len(df):,} recipes")
for col in ["tags", "ingredients", "steps"]:
    df[col] = df[col].apply(ast.literal_eval)

# 1) Label from tags.
df["label"] = df["tags"].apply(pick_label)
n_cuisine_tag = df["tags"].apply(lambda ts: any(t in CUISINES for t in ts)).sum()
print(f"{n_cuisine_tag:,} recipes have at least one candidate cuisine tag")
df = df[df["label"].notna()].copy()
print(f"{len(df):,} recipes left with exactly one cuisine after merge/specific rule")

# 2) Remove recipes with no ingredients or no steps.
df = df[(df["ingredients"].str.len() > 0) & (df["steps"].str.len() > 0)]

# 3) Remove exact duplicates (same ingredient list and same steps).
before = len(df)
key = df["ingredients"].apply(tuple).astype(str) + "||" + df["steps"].apply(tuple).astype(str)
df = df[~key.duplicated(keep="first")]
print(f"Removed {before - len(df):,} exact duplicates")

# 4) Keep cuisines with at least MIN_RECIPES recipes.
counts = df["label"].value_counts()
kept = counts[counts >= MIN_RECIPES].index
dropped = counts[counts < MIN_RECIPES]
df = df[df["label"].isin(kept)].copy()
print(f"\nKept {len(kept)} cuisines with >= {MIN_RECIPES} recipes: {len(df):,} recipes")
print(df["label"].value_counts().to_string())
print(f"Largest/smallest ratio: {counts[kept].max() / counts[kept].min():.1f} : 1")
if len(dropped):
    print(f"\nDropped (< {MIN_RECIPES}):")
    print(dropped.to_string())

# 5) Model input text (titles and tags are NOT used as input).
df["ingredients_text"] = df["ingredients"].apply(ingredients_text)
df["instructions_text"] = df["steps"].apply(instructions_text)

# 6) Stratified 80/10/10 split with a fixed seed.
train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
dev, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)

os.makedirs(OUT_DIR, exist_ok=True)
cols = {"id": "id", "name": "name", "label": "label",
        "ingredients_text": "ingredients", "instructions_text": "instructions"}
for split_name, part in [("train", train), ("dev", dev), ("test", test)]:
    part[list(cols)].rename(columns=cols).to_csv(
        os.path.join(OUT_DIR, f"{split_name}.csv"), index=False)
print(f"\nSplit sizes: train {len(train):,}, dev {len(dev):,}, test {len(test):,}")

table = pd.DataFrame({
    "train": train["label"].value_counts(),
    "dev": dev["label"].value_counts(),
    "test": test["label"].value_counts(),
})
table["total"] = table.sum(axis=1)
table = table.sort_values("total", ascending=False)
table.to_csv(os.path.join(OUT_DIR, "label_counts.csv"), index_label="cuisine")
print("\nRecipes per cuisine per split:")
print(table.to_string())

# 7) Samples for hand checks (raw text, so judges see the original recipe).
def raw_view(part):
    v = part[["id", "name", "label", "tags", "ingredients", "steps"]].copy()
    for c in ["tags", "ingredients", "steps"]:
        v[c] = v[c].apply(" | ".join)
    return v

checks = []
for c in ["canadian", "australian"]:
    sub = df[df["label"] == c]
    if len(sub):
        checks.append(sub.sample(min(20, len(sub)), random_state=SEED))
if checks:
    out = raw_view(pd.concat(checks))
    out["really_this_cuisine (y/n)"] = ""
    out.to_csv(os.path.join(OUT_DIR, "check_canadian_australian.csv"), index=False)

out = raw_view(df.sample(min(100, len(df)), random_state=SEED))
out["judge1_plausible (y/n)"] = ""
out["judge2_plausible (y/n)"] = ""
out.to_csv(os.path.join(OUT_DIR, "label_check_100.csv"), index=False)

print(f"\nWrote files to {OUT_DIR}: {sorted(os.listdir(OUT_DIR))}")

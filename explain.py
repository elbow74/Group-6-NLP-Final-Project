# Group 6 explanations: say why setting (c) predicted each test recipe's cuisine.
# Run after preprocess.py and experiments.py, in the same Kaggle session.
# Needs history.csv (cuisine, sentence, article), filled in by hand.
# Writes explanations.csv (every test recipe) and rating_sheet.csv (50 to rate).
import os
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA_DIR = "/kaggle/working/cuisine_data"
RESULTS_DIR = "/kaggle/working/results_no_canadian_australian"
HISTORY_PATH = "history.csv"
SETTING = "c_ingredients+instructions"
SEED = 42

history = pd.read_csv(HISTORY_PATH).set_index("cuisine")
assert history["sentence"].notna().all(), "fill in every sentence in history.csv first"

# Use exactly the recipes and cuisines the experiment run used.
saved = pd.read_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"))
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv")).fillna("")
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv")).fillna("")
train = train[train["label"].isin(saved["label"])]
test = test.merge(saved[["id", SETTING]], on="id")

# Same two vectorizers as setting (c) in experiments.py, fit on train only.
ing_vec = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True)
ins_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000,
                          stop_words="english", sublinear_tf=True)
X_train = sparse.hstack([ing_vec.fit_transform(train["ingredients"]),
                         ins_vec.fit_transform(train["instructions"])]).tocsr()
X_test = sparse.hstack([ing_vec.transform(test["ingredients"]),
                        ins_vec.transform(test["instructions"])]).tocsr()
n_ing = len(ing_vec.get_feature_names_out())
names = np.concatenate([ing_vec.get_feature_names_out(), ins_vec.get_feature_names_out()])

# Refit the tuned model and check it reproduces the reported predictions.
summary = pd.read_csv(os.path.join(RESULTS_DIR, "summary.csv"))
C = summary.loc[summary["system"] == SETTING, "best_C"].item()
model = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
model.fit(X_train, train["label"])
test["predicted"] = model.predict(X_test)
assert (test["predicted"] == test[SETTING]).all(), "predictions differ from experiments.py"
class_index = {cuisine: k for k, cuisine in enumerate(model.classes_)}


# ['a', 'b', 'c'] -> 'a, b and c'
def join(items):
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


explanations, faithful = [], []
for i, recipe in enumerate(test.itertuples()):
    # Contribution of each feature in this recipe to the predicted cuisine's score.
    row = X_test[i]
    contribution = row.data * model.coef_[class_index[recipe.predicted], row.indices]
    ranked = [j for c, j in sorted(zip(contribution, row.indices), reverse=True) if c > 0]
    ingredients = [names[j] for j in ranked if j < n_ing][:3]
    terms = [names[j] for j in ranked if j >= n_ing][:2]

    # Faithfulness: every cited word must appear in the recipe text itself.
    ingredient_ok = set(ingredients) <= set(recipe.ingredients.split())
    term_words = set(" ".join(terms).split())
    term_ok = term_words <= set(re.findall(r"\w+", recipe.instructions))
    faithful.append(ingredient_ok and term_ok)

    # Fixed template, then the history sentence for the predicted cuisine.
    text = f"Predicted cuisine: {recipe.predicted.replace('-', ' ').title()}."
    if ingredients:
        text += f" Supporting ingredients: {join([x.replace('_', ' ') for x in ingredients])}."
    if terms:
        quoted = [f'"{t}"' for t in terms]
        text += f" Supporting instruction terms: {join(quoted)}."
    source = history.loc[recipe.predicted]
    text += f' From Wikipedia ("{source["article"]}"): "{source["sentence"]}"'
    explanations.append(text)

test["explanation"] = explanations
test["faithful"] = faithful
columns = ["id", "label", "predicted", "faithful", "explanation"]
test[columns].to_csv(os.path.join(RESULTS_DIR, "explanations.csv"), index=False)
print(f"Explained {len(test):,} test recipes")
print(f"Faithful (every cited word is in the recipe): {test['faithful'].mean():.1%}")

# Rating sample: 35 correct (at least one per cuisine) and 15 misclassified, shuffled.
correct = test[test["predicted"] == test["label"]]
wrong = test[test["predicted"] != test["label"]]
one_each = correct.groupby("label").sample(1, random_state=SEED)
more = correct.drop(one_each.index).sample(35 - len(one_each), random_state=SEED)
errors = wrong.sample(15, random_state=SEED)
sheet = pd.concat([one_each, more, errors]).sample(frac=1, random_state=SEED)

# The gold label is left out so raters cannot tell which predictions were wrong.
sheet = sheet[["id", "ingredients", "instructions", "predicted", "explanation"]].copy()
sheet["correctness"] = ""
sheet["usefulness"] = ""
sheet.to_csv(os.path.join(RESULTS_DIR, "rating_sheet.csv"), index=False)

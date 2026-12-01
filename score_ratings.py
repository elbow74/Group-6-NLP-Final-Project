# Group 6 explanation ratings: mean score and Cohen's kappa for the two raters.
# Each rater fills in their own copy of rating_sheet.csv (correctness and
# usefulness, 1 to 3) and saves it as ratings_1.csv or ratings_2.csv.
import pandas as pd
from sklearn.metrics import cohen_kappa_score

rater_1 = pd.read_csv("ratings_1.csv")
rater_2 = pd.read_csv("ratings_2.csv")
ratings = rater_1.merge(rater_2, on="id", suffixes=("_1", "_2"))

print(f"{len(ratings)} explanations rated by both raters")
for scale in ["correctness", "usefulness"]:
    first, second = ratings[f"{scale}_1"], ratings[f"{scale}_2"]
    mean = (first.mean() + second.mean()) / 2
    kappa = cohen_kappa_score(first, second)
    print(f"{scale}: mean {mean:.2f}, Cohen's kappa {kappa:.2f}")

"""Group 6 core experiments: predict a recipe's cuisine from its text.

Input : train.csv, dev.csv, test.csv made by preprocess.py
        (columns id, name, label, ingredients, instructions).
Runs  :
  1. Baselines: most-frequent class, uniform random guess.
  2. TF-IDF + logistic regression in 4 feature settings, one vectorizer per field:
       (a) ingredients only
       (b) instructions only
       (c) ingredients + full instructions
       (d) ingredients + technique-lexicon features only (key control:
           instructions repeat ingredient names, so (d) asks whether the
           *cooking techniques* add anything beyond the ingredients)
       (e) ingredients + instructions with every ingredient word removed
           (second control: if (c) beats (a) only because the steps repeat
           the ingredient names, (e) should fall back to about (a))
  3. C tuned on dev by macro F1; each tuned model is scored ONCE on test.
  4. McNemar's test on test predictions: (a) vs (b), (c), (d), (e), and (c) vs (e).
  5. Confusion matrix + most-confused cuisine pairs for the best setting
     (best = highest dev macro F1, so test is never used to choose).
  6. Top logistic-regression weights per cuisine (for the explanations).

Outputs (in RESULTS_DIR):
  summary.csv            one row per system: best C, dev macro F1, test accuracy,
                         macro precision / recall / F1
  per_class_f1.csv       test F1 for each cuisine x system
  dev_tuning.csv         dev macro F1 for every C tried
  mcnemar.csv            b, c, statistic, p-value for each comparison
  confusion_matrix.csv   counts, best setting (rows = true, cols = predicted)
  confusion_matrix.png   row-normalised heat map of the same
  top_confused_pairs.csv most frequent (true -> predicted) mistakes
  top_weights.csv        top features per cuisine for every LR setting
  test_predictions.csv   gold label + every system's prediction per test recipe
  macro_f1_by_setting.png bar chart of test macro F1

Kaggle: run preprocess.py first IN THE SAME NOTEBOOK SESSION (its output in
/kaggle/working/cuisine_data disappears when the session restarts), then paste
this file into a new cell and run it.
Set ONLY_E = True to run just setting (e) (plus whatever it needs for the
McNemar tests) without redoing the whole experiment.
Command line: python experiments.py [data_dir] [results_dir] [--drop-noisy] [--only-e]
Uses pandas, scikit-learn, scipy, and matplotlib for the two plots.
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest, chi2
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

# ---------------------------------------------------------------- settings
# Set to True to rerun everything without the canadian and australian labels
# (these tags may reflect where the poster lives, not the dish's origin).
DROP_NOISY = False
# Set to True to run ONLY setting (e). It reuses (a) and (c) test predictions
# from an earlier full run in RESULTS_DIR if they are still there; otherwise it
# refits (a) and (c) too. Writes *_e.csv files and leaves the full-run files alone.
ONLY_E = False
NOISY_LABELS = ["canadian", "australian"]

DATA_DIR = "/kaggle/working/cuisine_data"
RESULTS_DIR = "/kaggle/working/results"
C_GRID = [0.1, 0.3, 1, 3, 10]
SEED = 42
TOP_K_WEIGHTS = 15
TOP_K_PAIRS = 20

# Command-line use. In a notebook sys.argv holds kernel arguments, so only
# take arguments that look like ours.
_args = [a for a in sys.argv[1:] if not a.startswith("-") and not a.endswith(".json")]
if "--drop-noisy" in sys.argv:
    DROP_NOISY = True
if "--only-e" in sys.argv:
    ONLY_E = True
if _args:
    DATA_DIR = _args[0]
    RESULTS_DIR = _args[1] if len(_args) > 1 else "results"
if DROP_NOISY:
    RESULTS_DIR = RESULTS_DIR.rstrip("/") + "_no_canadian_australian"

if not os.path.exists(os.path.join(DATA_DIR, "train.csv")):
    raise FileNotFoundError(
        f"No train.csv in {DATA_DIR}. Run preprocess.py first in this same "
        "notebook session (Kaggle clears /kaggle/working when the session restarts)."
    )

# ---------------------------------------------------------------- technique lexicon
# Majumder et al. (2019) built a list of 58 cooking techniques from the 384
# cooking actions of Bosselut et al. (2018), but the paper does not print the
# list (it names only bake, combine, pour, boil). The list below is OUR
# RECONSTRUCTION: 58 common cooking techniques including those four. Say so in
# the paper. Each entry maps a technique name to a regex that matches its
# common inflections (bake / bakes / baked / baking).
TECHNIQUES = {
    "bake": r"bak(e|es|ed|ing)",
    "barbecue": r"(barbecu\w*|barbeque\w*|bbq)",
    "baste": r"bast(e|es|ed|ing)",
    "beat": r"beat(s|en|ing)?",
    "blanch": r"blanch(es|ed|ing)?",
    "blend": r"blend(s|ed|ing)?",
    "boil": r"boil(s|ed|ing)?",
    "braise": r"brais(e|es|ed|ing)",
    "brine": r"brin(e|es|ed|ing)",
    "broil": r"broil(s|ed|ing)?",
    "brown": r"brown(s|ed|ing)",
    "caramelize": r"carameli[sz](e|es|ed|ing)",
    "chill": r"chill(s|ed|ing)?",
    "chop": r"chop(s|ped|ping)?",
    "coat": r"coat(s|ed|ing)?",
    "combine": r"combin(e|es|ed|ing)",
    "cream": r"cream(ed|ing)",
    "crush": r"crush(es|ed|ing)?",
    "deep_fry": r"deep[- ]?fr(y|ies|ied|ying)",
    "deglaze": r"deglaz(e|es|ed|ing)",
    "dice": r"dic(e|es|ed|ing)",
    "drain": r"drain(s|ed|ing)?",
    "dredge": r"dredg(e|es|ed|ing)",
    "ferment": r"ferment(s|ed|ing)?",
    "flambe": r"flamb(e|é|eed|éed|eing)",
    "fold": r"fold(s|ed|ing)?",
    "freeze": r"(freez(e|es|ing)|froze|frozen)",
    "fry": r"fr(y|ies|ied|ying)",
    "garnish": r"garnish(es|ed|ing)?",
    "glaze": r"glaz(e|es|ed|ing)",
    "grate": r"grat(e|es|ed|ing)",
    "grill": r"grill(s|ed|ing)?",
    "grind": r"grind(s|ing)?",  # not "ground": ground beef is an ingredient
    "knead": r"knead(s|ed|ing)?",
    "marinate": r"marinat(e|es|ed|ing)",
    "mash": r"mash(es|ed|ing)?",
    "melt": r"melt(s|ed|ing)?",
    "mince": r"minc(e|es|ed|ing)",
    "mix": r"mix(es|ed|ing)?",
    "pickle": r"pickl(e|es|ed|ing)",
    "poach": r"poach(es|ed|ing)?",
    "pour": r"pour(s|ed|ing)?",
    "puree": r"pur(e|é)e(s|d|ing)?",
    "reduce": r"reduc(e|es|ed|ing)",
    "roast": r"roast(s|ed|ing)?",
    "roll": r"roll(s|ed|ing)?",
    "saute": r"saut(e|é)(s|ed|éed|eed|ing)?",
    "scramble": r"scrambl(e|es|ed|ing)",
    "sear": r"sear(s|ed|ing)?",
    "shred": r"shred(s|ded|ding)?",
    "simmer": r"simmer(s|ed|ing)?",
    "slow_cook": r"(slow[- ]?cook\w*|crock[- ]?pot)",
    "smoke": r"smok(e|es|ed|ing)",
    "steam": r"steam(s|ed|ing)?",
    "stew": r"stew(s|ed|ing)?",
    "stir_fry": r"stir[- ]?fr(y|ies|ied|ying)",
    "toast": r"toast(s|ed|ing)?",
    "whisk": r"whisk(s|ed|ing)?",
}
# Some entries above are distinct techniques that share a word (deep_fry,
# stir_fry also contain "fry"); the plain "fry" count includes them, which is
# fine for a bag-of-techniques feature.
assert len(TECHNIQUES) == 58, len(TECHNIQUES)
TECH_RES = [(name, re.compile(r"\b" + pat + r"\b")) for name, pat in TECHNIQUES.items()]


def techniques_text(instructions):
    """'preheat oven. bake 20 min, then drain' -> 'bake drain'
    Keeps ONLY technique words, one token per mention, so setting (d) sees
    how a dish is cooked but not which ingredients the steps mention."""
    out = []
    for name, rx in TECH_RES:
        out += [name] * len(rx.findall(instructions))
    return " ".join(out)


TECH_ANY = re.compile("|".join(f"(?:{pat})" for pat in TECHNIQUES.values()))


def build_ingredient_vocab(ingredient_texts):
    """All single words used inside ingredient names in TRAIN
    ('olive_oil soy_sauce' -> {olive, oil, soy, sauce})."""
    vocab = set()
    for text in ingredient_texts:
        for tok in text.split():
            vocab.update(w for w in tok.split("_") if w)
    return vocab


def is_ingredient_word(w, vocab):
    """Match simple plurals both ways (onion / onions, tomato / tomatoes)."""
    return (w in vocab or w + "s" in vocab or w + "es" in vocab
            or (w.endswith("s") and w[:-1] in vocab)
            or (w.endswith("es") and w[:-2] in vocab))


def remove_ingredient_words(instructions, own_ingredients, vocab):
    """Delete every word that names an ingredient: words from this recipe's own
    ingredient list AND any word in the train ingredient vocabulary.
    Technique words are kept even if they appear in an ingredient name
    (baking_powder, smoked_paprika), so (e) still sees how the dish is cooked."""
    own = build_ingredient_vocab([own_ingredients])

    def repl(m):
        w = m.group(0)
        if TECH_ANY.fullmatch(w):
            return w
        if is_ingredient_word(w, own) or is_ingredient_word(w, vocab):
            return " "
        return w
    return re.sub(r"\s+", " ", re.sub(r"[a-z]+", repl, instructions)).strip()


# ---------------------------------------------------------------- data
def load(split):
    df = pd.read_csv(os.path.join(DATA_DIR, f"{split}.csv"))
    df["ingredients"] = df["ingredients"].fillna("")
    df["instructions"] = df["instructions"].fillna("")
    if DROP_NOISY:
        df = df[~df["label"].isin(NOISY_LABELS)].reset_index(drop=True)
    df["techniques"] = df["instructions"].apply(techniques_text)
    return df


train, dev, test = load("train"), load("dev"), load("test")
LABELS = sorted(train["label"].unique())
print(f"Data from {DATA_DIR}" + ("  (canadian + australian DROPPED)" if DROP_NOISY else ""))
print(f"train {len(train):,}  dev {len(dev):,}  test {len(test):,}  cuisines {len(LABELS)}")
print(f"Recipes with no technique word found: "
      f"{(train['techniques'] == '').mean():.1%} of train")

ING_VOCAB = build_ingredient_vocab(train["ingredients"])
for _df in (train, dev, test):
    _df["instructions_noing"] = [
        remove_ingredient_words(ins, ing, ING_VOCAB)
        for ins, ing in zip(_df["instructions"], _df["ingredients"])]
_before = train["instructions"].str.split().str.len().sum()
_after = train["instructions_noing"].str.split().str.len().sum()
print(f"Setting (e): removed {1 - _after / _before:.1%} of instruction words "
      f"(ingredient vocabulary: {len(ING_VOCAB):,} words)")
print("  example before:", train["instructions"].iloc[0][:150])
print("  example after: ", train["instructions_noing"].iloc[0][:150])
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------- features
def make_vectorizer(field):
    """One TF-IDF vectorizer per field, fit on train only."""
    if field == "ingredients":
        # preprocess.py already joined each ingredient into one token
        # (olive_oil), so split on whitespace only.
        return TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True)
    if field in ("instructions", "instructions_noing"):
        return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000,
                               stop_words="english", sublinear_tf=True)
    if field == "techniques":
        return TfidfVectorizer(token_pattern=r"\S+", vocabulary=list(TECHNIQUES),
                               sublinear_tf=True)
    raise ValueError(field)


SETTINGS = {
    "a_ingredients": ["ingredients"],
    "b_instructions": ["instructions"],
    "c_ingredients+instructions": ["ingredients", "instructions"],
    "d_ingredients+techniques": ["ingredients", "techniques"],
    "e_ingredients+instructions_no_ingredient_words": ["ingredients", "instructions_noing"],
}
E = "e_ingredients+instructions_no_ingredient_words"


def build(fields):
    """Fit one vectorizer per field on train; stack the fields side by side."""
    Xs = {"train": [], "dev": [], "test": []}
    names = []
    for f in fields:
        vec = make_vectorizer(f)
        Xs["train"].append(vec.fit_transform(train[f]))
        Xs["dev"].append(vec.transform(dev[f]))
        Xs["test"].append(vec.transform(test[f]))
        prefix = "ins" if f.startswith("instructions") else f[:3]
        names += [f"{prefix}:{n}" for n in vec.get_feature_names_out()]
    return {k: sparse.hstack(v).tocsr() for k, v in Xs.items()}, np.array(names)


# ---------------------------------------------------------------- evaluation
def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return {"test_accuracy": accuracy_score(y_true, y_pred),
            "test_macro_precision": p, "test_macro_recall": r, "test_macro_f1": f}


def macro_f1(y_true, y_pred):
    return precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)[2]


# ---------------------------------------------------------------- 4) McNemar
def mcnemar(gold, p1, p2):
    """b = system 1 right & system 2 wrong, c = the reverse.
    Exact binomial test when b + c < 25, else chi-square with continuity
    correction (the standard textbook version)."""
    r1, r2 = (p1 == gold), (p2 == gold)
    b, c = int((r1 & ~r2).sum()), int((~r1 & r2).sum())
    if b + c == 0:
        return b, c, 0.0, 1.0, "none"
    if b + c < 25:
        return b, c, float(min(b, c)), binomtest(min(b, c), b + c, 0.5).pvalue, "exact"
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, stat, chi2.sf(stat, df=1), "chi2"


def mcnemar_table(pairs_to_test):
    rows = []
    for s1, s2 in pairs_to_test:
        b, c, stat, p, kind = mcnemar(gold, preds[s1], preds[s2])
        rows.append({"comparison": f"{s1} vs {s2}",
                     "first_right_second_wrong (b)": b,
                     "first_wrong_second_right (c)": c,
                     "statistic": stat, "p_value": p, "test": kind,
                     "significant_at_0.05": p < 0.05})
    return pd.DataFrame(rows)


summary, preds, per_class, tuning, weights = [], {}, {}, [], []
gold = test["label"].values


def run_lr(setting, fields, c_grid):
    """Fit on train for each C, keep the best by dev macro F1, score once on test."""
    t0 = time.time()
    X, feat_names = build(fields)
    best = (-1, None, None)
    for C in c_grid:
        clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
        clf.fit(X["train"], train["label"])
        f1 = macro_f1(dev["label"], clf.predict(X["dev"]))
        tuning.append({"system": setting, "C": C, "dev_macro_f1": f1})
        print(f"  {setting:28s} C={C:<5} dev macro F1 = {f1:.4f}")
        if f1 > best[0]:
            best = (f1, C, clf)
    dev_f1, C, clf = best
    preds[setting] = clf.predict(X["test"])          # the one look at test
    summary.append({"system": setting, "best_C": C, "dev_macro_f1": dev_f1,
                    **scores(gold, preds[setting])})
    print(f"{setting}: best C={C}, {X['train'].shape[1]:,} features, "
          f"test macro F1 = {summary[-1]['test_macro_f1']:.4f} ({time.time() - t0:.0f}s)\n")

    # 6) Top weights per cuisine (positive = evidence FOR that cuisine).
    for i, cuisine in enumerate(clf.classes_):
        top = np.argsort(clf.coef_[i])[::-1][:TOP_K_WEIGHTS]
        for rank, j in enumerate(top, 1):
            weights.append({"system": setting, "cuisine": cuisine, "rank": rank,
                            "feature": feat_names[j], "weight": clf.coef_[i, j]})


if ONLY_E:
    # ------------------------------------------------------------ (e) only
    A, C_ = "a_ingredients", "c_ingredients+instructions"
    old_preds = os.path.join(RESULTS_DIR, "test_predictions.csv")
    old_summary = os.path.join(RESULTS_DIR, "summary.csv")
    if os.path.exists(old_preds):
        prev = pd.read_csv(old_preds)
        if list(prev["id"]) == list(test["id"]) and {A, C_} <= set(prev.columns):
            preds[A], preds[C_] = prev[A].values, prev[C_].values
            print(f"Reusing (a) and (c) test predictions from {old_preds}")
    if A not in preds:
        # Earlier results are gone (e.g. the session restarted): refit (a) and
        # (c). Use their tuned C from an old summary.csv if one exists.
        best_c = {}
        if os.path.exists(old_summary):
            best_c = pd.read_csv(old_summary).set_index("system")["best_C"].to_dict()
        print("No earlier (a)/(c) predictions found, refitting them first.")
        for name in (A, C_):
            grid = [best_c[name]] if name in best_c else C_GRID
            run_lr(name, SETTINGS[name], grid)
    run_lr(E, SETTINGS[E], C_GRID)

    pd.DataFrame(summary).to_csv(os.path.join(RESULTS_DIR, "summary_e.csv"), index=False)
    pd.DataFrame(tuning).to_csv(os.path.join(RESULTS_DIR, "dev_tuning_e.csv"), index=False)
    pd.DataFrame([w for w in weights if w["system"] == E]).to_csv(
        os.path.join(RESULTS_DIR, "top_weights_e.csv"), index=False)
    out = test[["id", "name", "label"]].copy()
    out[E] = preds[E]
    out.to_csv(os.path.join(RESULTS_DIR, "test_predictions_e.csv"), index=False)
    pc = pd.DataFrame({E: precision_recall_fscore_support(
        gold, preds[E], labels=LABELS, average=None, zero_division=0)[2]}, index=LABELS)
    pc.to_csv(os.path.join(RESULTS_DIR, "per_class_f1_e.csv"), index_label="cuisine")

    mc = mcnemar_table([(A, E), (C_, E)])
    mc.to_csv(os.path.join(RESULTS_DIR, "mcnemar_e.csv"), index=False)
    e_row = summary[-1]
    print("=== Setting (e) on test ===")
    print(pd.DataFrame([e_row]).round(4).to_string(index=False))
    for name in (A, C_):
        print(f"  {name}: test macro F1 = {macro_f1(gold, preds[name]):.4f}")
    print("\n=== McNemar's test for (e) ===")
    print(mc.to_string(index=False))
    print(f"\nWrote *_e.csv files to {RESULTS_DIR}")

else:
    # ------------------------------------------------------------ full run
    # 1) Baselines (fit on train labels only).
    for name, strategy in [("baseline_most_frequent", "most_frequent"),
                           ("baseline_random", "uniform")]:
        clf = DummyClassifier(strategy=strategy, random_state=SEED)
        clf.fit(np.zeros((len(train), 1)), train["label"])
        preds[name] = clf.predict(np.zeros((len(test), 1)))
        dev_f1 = macro_f1(dev["label"], clf.predict(np.zeros((len(dev), 1))))
        summary.append({"system": name, "best_C": None, "dev_macro_f1": dev_f1,
                        **scores(gold, preds[name])})

    # 2-3) Logistic regression in every setting, C tuned on dev.
    for setting, fields in SETTINGS.items():
        run_lr(setting, fields, C_GRID)

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    pd.DataFrame(tuning).to_csv(os.path.join(RESULTS_DIR, "dev_tuning.csv"), index=False)
    pd.DataFrame(weights).to_csv(os.path.join(RESULTS_DIR, "top_weights.csv"), index=False)

    for name, p in preds.items():
        per_class[name] = precision_recall_fscore_support(
            gold, p, labels=LABELS, average=None, zero_division=0)[2]
    per_class = pd.DataFrame(per_class, index=LABELS)
    per_class["test_support"] = test["label"].value_counts().reindex(LABELS).values
    per_class.to_csv(os.path.join(RESULTS_DIR, "per_class_f1.csv"), index_label="cuisine")

    out = test[["id", "name", "label"]].copy()
    for name, p in preds.items():
        out[name] = p
    out.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)

    print("=== Test results (each model tuned on dev, scored once on test) ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== Test F1 per cuisine ===")
    print(per_class.round(3).to_string())

    # 4) McNemar
    A = "a_ingredients"
    mc = mcnemar_table([(A, "b_instructions"), (A, "c_ingredients+instructions"),
                        (A, "d_ingredients+techniques"), (A, E),
                        ("c_ingredients+instructions", E)])
    mc.to_csv(os.path.join(RESULTS_DIR, "mcnemar.csv"), index=False)
    print("\n=== McNemar's test ===")
    print(mc.to_string(index=False))

    # 5) confusion
    lr_rows = summary[summary["system"].isin(SETTINGS)]
    best_setting = lr_rows.loc[lr_rows["dev_macro_f1"].idxmax(), "system"]
    cm = confusion_matrix(gold, preds[best_setting], labels=LABELS)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
        os.path.join(RESULTS_DIR, "confusion_matrix.csv"), index_label="true \\ predicted")

    pairs = []
    for i, t in enumerate(LABELS):
        for j, p in enumerate(LABELS):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": t, "predicted": p, "count": int(cm[i, j]),
                              "share_of_true_class": cm[i, j] / cm[i].sum()})
    pairs = pd.DataFrame(pairs).sort_values("count", ascending=False).head(TOP_K_PAIRS)
    pairs.to_csv(os.path.join(RESULTS_DIR, "top_confused_pairs.csv"), index=False)
    print(f"\n=== Most confused pairs, best setting by dev macro F1: {best_setting} ===")
    print(pairs.round(3).to_string(index=False))

    # ---------------------------------------------------------------- plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        norm = cm / cm.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=90, fontsize=8)
        ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
        ax.set_xlabel("Predicted cuisine")
        ax.set_ylabel("True cuisine")
        ax.set_title(f"Confusion matrix (row-normalised), {best_setting}, test set")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(summary["system"], summary["test_macro_f1"], color="#4a7fb5")
        for y, v in enumerate(summary["test_macro_f1"]):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Test macro F1")
        ax.set_xlim(0, max(1.0, summary["test_macro_f1"].max() + 0.1))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "macro_f1_by_setting.png"), dpi=200)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed; skipped the two plots (CSVs are written).")

    print(f"\nWrote results to {RESULTS_DIR}: {sorted(os.listdir(RESULTS_DIR))}")

"""
Phishing URL detector - benchmark script (SGD Classifier only).

Dataset: PhiUSIIL Phishing URL Dataset (UCI #967), 50,000-row sample.

What it does:
  1. Loads the dataset and prepares the numeric features.
  2. Trains an SGD Classifier twice: with all features, and without the
     4 "derived" features.
  3. Prints accuracy, precision, recall and F1 for both runs.
  4. Saves results.csv, a confusion matrix and a feature-importance chart
     into the outputs/ folder.
"""
from pathlib import Path                       # file paths that work on any OS

import matplotlib
matplotlib.use("Agg")                          # draw charts to files; no window needed
import matplotlib.pyplot as plt                # basic plotting
import pandas as pd                            # tables and CSV reading/writing
from sklearn.base import clone                 # makes a fresh, untrained copy of a model
from sklearn.linear_model import SGDClassifier # the one model used in this project
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split   # train/test split
from sklearn.pipeline import make_pipeline             # scaler + model in one object
from sklearn.preprocessing import StandardScaler       # puts features on the same scale

# Folders: BASE is the project folder, OUT is where results are saved
BASE = Path(__file__).parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)                       # create outputs/ if it does not exist

# Four columns the dataset authors computed against their own lists of known
# sites. Very strong clues, so the model is also tested without them.
DERIVED = ["URLSimilarityIndex", "CharContinuationRate",
           "TLDLegitimateProb", "URLCharProb"]

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(BASE / "data" / "phiusiil_sample_50k.csv")
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# --------------------------------------------------------------- 2. Clean
# The dataset uses 1 = legitimate, 0 = phishing; flip it so phishing = 1
y = 1 - df["label"]
# Keep only numeric columns (drops the text columns URL, Domain, TLD, ...)
X = df.drop(columns=["label"]).select_dtypes("number")
print(f"Using {X.shape[1]} numeric features. Phishing share: {y.mean():.1%}")

# --------------------------------------------------------------- 3. Split
# 80% for training, 20% for testing; stratify keeps the class ratio equal
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ---------------------------------------------------- 4 & 5. Train + test
# The SGD Classifier model (the only model in this project)
base_model = make_pipeline(
    StandardScaler(),                          # scale features first
    SGDClassifier(loss="log_loss",             # logistic loss -> gives probabilities
                  max_iter=1000,               # max passes over the data
                  random_state=42),            # reproducible results
)

# Two experiments: every feature, and every feature except the derived ones
feature_sets = {
    "all features": list(X.columns),
    "without derived features": [c for c in X.columns if c not in DERIVED],
}

rows, fitted = [], {}                          # rows -> results table, fitted -> saved models
for set_name, cols in feature_sets.items():
    model = clone(base_model)                  # fresh untrained copy for each experiment
    model.fit(X_train[cols], y_train)          # learn from the training rows
    pred = model.predict(X_test[cols])         # predict the unseen test rows
    fitted[set_name] = (model, cols, pred)     # keep for the charts below
    rows.append({
        "features": set_name,
        "model": "SGD Classifier",
        "accuracy": accuracy_score(y_test, pred),     # share of correct predictions
        "precision": precision_score(y_test, pred),   # flagged phishing that really was phishing
        "recall": recall_score(y_test, pred),         # share of real phishing that was caught
        "f1": f1_score(y_test, pred),                 # balance of precision and recall
    })

# Round to 4 decimals, print, and save as CSV
results = pd.DataFrame(rows).round(4)
print("\nResults (phishing = positive class):")
print(results.to_string(index=False))
results.to_csv(OUT / "results.csv", index=False)

# ------------------------------------------------------------- 6. Charts
# Confusion matrix of the SGD Classifier (all features)
_, _, pred = fitted["all features"]
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["legitimate", "phishing"], cmap="Blues")
plt.title("SGD Classifier - confusion matrix")
plt.savefig(OUT / "confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

# Top 10 most important features of the SGD Classifier (all features).
# For a linear model, importance = size of the learned coefficient.
model, cols, _ = fitted["all features"]
coefs = model.named_steps["sgdclassifier"].coef_[0]    # reach into the pipeline
top = pd.Series(abs(coefs), cols).nlargest(10).sort_values()
top.plot.barh(title="Top 10 important features (SGD Classifier)")
plt.xlabel("Absolute coefficient")
plt.savefig(OUT / "feature_importance.png", dpi=120, bbox_inches="tight")
plt.close()

print(f"\nSaved results.csv and 2 charts to: {OUT}")

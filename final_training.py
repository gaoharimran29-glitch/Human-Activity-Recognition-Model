import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.multioutput import MultiOutputClassifier
from skmultilearn.model_selection import iterative_train_test_split

from sklearn.metrics import (
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    jaccard_score
)

from lightgbm import LGBMClassifier

import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType


# =========================
# CREATE OUTPUT FOLDERS
# =========================

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)


# =========================
# LOAD DATA
# =========================

print("\nLoading dataset...\n")

df = pd.read_csv("Cleaned_production_data.csv")

label_cols = [c for c in df.columns if c.startswith("label:")]
feature_cols = [c for c in df.columns if c not in label_cols]

X = df[feature_cols]
y = df[label_cols]

print("Feature shape:", X.shape)
print("Label shape:", y.shape)


# =========================
# ITERATIVE TRAIN TEST SPLIT
# (best for multilabel data)
# =========================

X_np = X.values
y_np = y.values

X_train, y_train, X_test, y_test = iterative_train_test_split(
    X_np,
    y_np,
    test_size=0.2
)

y_test_df = pd.DataFrame(y_test, columns=label_cols)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)


# =========================
# LIGHTGBM MODEL
# =========================

base_model = LGBMClassifier(

    objective="binary",
    class_weight="balanced",

    n_estimators=600,
    learning_rate=0.03,

    num_leaves=63,
    max_depth=-1,

    min_child_samples=30,
    subsample=0.8,
    colsample_bytree=0.8,

    reg_alpha=0.1,
    reg_lambda=0.1,

    n_jobs=-1
)

model = MultiOutputClassifier(base_model, n_jobs=-1)


print("\nTraining model...\n")

model.fit(X_train, y_train)

best_model = model

print("\nTraining finished.")


# =========================
# PREDICTION PROBABILITIES
# =========================

probs = np.array([
    est.predict_proba(X_test)[:,1]
    for est in best_model.estimators_
]).T


# =========================
# THRESHOLD OPTIMIZATION
# =========================

thresholds = []

print("\nOptimizing thresholds...\n")

for i in range(probs.shape[1]):

    best_t = 0.5
    best_f1 = 0

    for t in np.arange(0.05, 0.95, 0.05):

        pred = (probs[:, i] > t).astype(int)

        f1 = f1_score(
            y_test_df.iloc[:, i],
            pred,
            zero_division=0
        )

        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    thresholds.append(best_t)

thresholds = np.array(thresholds)


# =========================
# FINAL PREDICTIONS
# =========================

y_pred = (probs > thresholds).astype(int)


# =========================
# METRICS
# =========================

subset_acc = (y_test == y_pred).all(axis=1).mean()

f1_micro = f1_score(y_test, y_pred, average="micro", zero_division=0)
f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

precision = precision_score(y_test, y_pred, average="micro", zero_division=0)
recall = recall_score(y_test, y_pred, average="micro", zero_division=0)

jaccard = jaccard_score(y_test, y_pred, average="micro", zero_division=0)

ham = hamming_loss(y_test, y_pred)


print("\n==============================")
print("FINAL MODEL METRICS")
print("==============================\n")

print("Subset Accuracy :", subset_acc)
print("F1 Micro        :", f1_micro)
print("F1 Macro        :", f1_macro)
print("F1 Weighted     :", f1_weighted)

print("Precision       :", precision)
print("Recall          :", recall)

print("Jaccard Score   :", jaccard)
print("Hamming Loss    :", ham)


# =========================
# SAVE PYTHON MODEL
# =========================

print("\nSaving Python model...\n")

joblib.dump(best_model, "models/lightgbm_model.pkl")


# =========================
# SAVE THRESHOLDS
# =========================

with open("models/thresholds.json", "w") as f:
    json.dump(thresholds.tolist(), f)

print("Thresholds saved.")


# =========================
# EXPORT ONNX MODELS
# (1 model per label)
# =========================

print("\nExporting ONNX models...\n")

initial_type = [('float_input', FloatTensorType([None, X.shape[1]]))]

for i, estimator in enumerate(best_model.estimators_ , start=1):

    onnx_model = onnxmltools.convert_lightgbm(
        estimator,
        initial_types=initial_type
    )

    with open(f"models/label_model_{i}.onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())


print("ONNX models exported.")

with open("models/feature_columns.json","w") as f:
    json.dump(feature_cols, f)

with open("models/label_names.json" , 'w') as f:
    json.dump(label_cols, f)

# =========================
# GLOBAL FEATURE IMPORTANCE
# =========================

print("\nGenerating feature importance plot...\n")

importances = np.mean(
    [est.feature_importances_ for est in best_model.estimators_],
    axis=0
)

indices = np.argsort(importances)[::-1][:20]

plt.figure(figsize=(10,6))

plt.bar(range(len(indices)), importances[indices])

plt.xticks(
    range(len(indices)),
    [feature_cols[i] for i in indices],
    rotation=90
)

plt.title("Top 20 Feature Importance")

plt.tight_layout()

plt.savefig("plots/feature_importance.png")

plt.close()


# =========================
# LABEL DISTRIBUTION
# =========================

print("Generating label distribution plot...\n")

label_counts = y.sum().sort_values(ascending=False)

plt.figure(figsize=(10,6))

label_counts.plot(kind="bar")

plt.title("Label Distribution")

plt.tight_layout()

plt.savefig("plots/label_distribution.png")

plt.close()


# =========================
# PREDICTION DENSITY
# =========================

print("Generating prediction density plot...\n")

pred_counts = y_pred.sum(axis=1)

plt.figure(figsize=(8,5))

plt.hist(pred_counts, bins=20)

plt.title("Predicted Labels per Sample")

plt.tight_layout()

plt.savefig("plots/prediction_density.png")

plt.close()


print("\n====================================")
print("TRAINING COMPLETE")
print("====================================")

print("\nSaved artifacts:")

print("models/lightgbm_model.pkl")
print("models/thresholds.json")
print("models/label_model_*.onnx")

print("\nPlots:")
print("plots/feature_importance.png")
print("plots/label_distribution.png")
print("plots/prediction_density.png")


""" ==============================
FINAL MODEL METRICS
==============================

Subset Accuracy : 0.5542997217437392
F1 Micro        : 0.7409615765676508
F1 Macro        : 0.6585175259730766
F1 Weighted     : 0.7458389480086839
Precision       : 0.7111268628332353
Recall          : 0.7734092960288809
Jaccard Score   : 0.5885138712031248
Hamming Loss    : 0.02822804253836452 """

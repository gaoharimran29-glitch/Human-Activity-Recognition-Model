import time
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    jaccard_score
)

from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# =========================
# LOAD DATA
# =========================

df = pd.read_csv("Cleaned_production_data.csv")

label_cols = [c for c in df.columns if c.startswith("label:")]
feature_cols = [c for c in df.columns if c not in label_cols]

X = df[feature_cols]
y = df[label_cols]

print("Features:", X.shape)
print("Labels:", y.shape)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# =========================
# SCALING
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================
# MODELS
# =========================

models = {

    "Logistic Regression":
        MultiOutputClassifier(LogisticRegression(max_iter=200, n_jobs=-1)),

    "SGD":
        MultiOutputClassifier(SGDClassifier(loss="log_loss")),

    "Linear SVM":
        MultiOutputClassifier(LinearSVC()),

    "LightGBM":
        MultiOutputClassifier(
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                n_jobs=-1
            )
        ),

    "XGBoost":
        MultiOutputClassifier(
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1
            )
        ),

    "CatBoost":
        MultiOutputClassifier(
            CatBoostClassifier(
                iterations=200,
                learning_rate=0.05,
                depth=6,
                verbose=0
            )
        ),

    "MLP":
        MultiOutputClassifier(
            MLPClassifier(
                hidden_layer_sizes=(64,32),
                max_iter=30,
                early_stopping=True
            )
        )
}


# =========================
# TRAIN + EVALUATE
# =========================

results = []

for name, model in models.items():

    print("\n========================")
    print("Training:", name)

    start = time.time()

    model.fit(X_train, y_train)

    train_time = time.time() - start

    y_pred = model.predict(X_test)

    # Metrics

    acc = accuracy_score(y_test, y_pred)

    f1_micro = f1_score(y_test, y_pred, average="micro")
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    precision = precision_score(y_test, y_pred, average="micro")
    recall = recall_score(y_test, y_pred, average="micro")

    jaccard = jaccard_score(y_test, y_pred, average="micro")

    ham = hamming_loss(y_test, y_pred)

    print("Accuracy:", acc)
    print("F1 Micro:", f1_micro)
    print("F1 Macro:", f1_macro)
    print("Precision:", precision)
    print("Recall:", recall)
    print("Jaccard:", jaccard)
    print("Hamming Loss:", ham)
    print("Training Time:", train_time)

    results.append({
        "Model": name,
        "Accuracy": acc,
        "F1 Micro": f1_micro,
        "F1 Macro": f1_macro,
        "F1 Weighted": f1_weighted,
        "Precision": precision,
        "Recall": recall,
        "Jaccard": jaccard,
        "Hamming Loss": ham,
        "Training Time": train_time
    })


# =========================
# LEADERBOARD
# =========================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Micro",
    ascending=False
)

print("\n========================")
print("FINAL LEADERBOARD")
print("========================")

print(results_df)


### Output:- Clearly LightGBM is the winner
""" ========================
Training: Logistic Regression
Accuracy: 0.2569100304756857
F1 Micro: 0.3637975380606687
F1 Macro: 0.09502084822489484
Precision: 0.6397713583862815
Recall: 0.25416158393544147
Jaccard: 0.2223426174469098
Hamming Loss: 0.046491370129901996
Training Time: 56.42403483390808

========================
Training: SGD
Accuracy: 0.2522724261295879
F1 Micro: 0.346954110141126
F1 Macro: 0.10106846527890301
Precision: 0.6377059059863399
Recall: 0.23830346251290233
Jaccard: 0.2098877667399461
Hamming Loss: 0.04691685192546462
Training Time: 22.36530113220215

========================
Training: Linear SVM
Accuracy: 0.24385848681595335
F1 Micro: 0.34012407721900667
F1 Macro: 0.06688000704742268
Precision: 0.6508555511341027
Recall: 0.230214882237027
Jaccard: 0.20490933843365544
Hamming Loss: 0.046718097453488996
Training Time: 63.09257102012634

Training: LightGBM
Accuracy: 0.5287001457532794
F1 Micro: 0.6979423511496713
F1 Macro: 0.5355880744174729
Precision: 0.8260027449622247
Recall: 0.6042601107253448
Jaccard: 0.5360302992466808
Hamming Loss: 0.02735401361345445
Training Time: 88.47013735771179

========================
Training: XGBoost
Accuracy: 0.5251225652577183
F1 Micro: 0.6932409960176797
F1 Macro: 0.5094178538262897
Precision: 0.8311471969359112
Recall: 0.594585718307216
Jaccard: 0.5305040898169001
Hamming Loss: 0.027520378467774786
Training Time: 179.77349281311035

========================
Training: CatBoost
Accuracy: 0.4602226050086127
F1 Micro: 0.6305842610715162
F1 Macro: 0.38545659556411055
Precision: 0.8045488300304323
Recall: 0.5184761189828282
Jaccard: 0.4604768611502338
Hamming Loss: 0.031770779657357105
Training Time: 331.77955651283264
 """
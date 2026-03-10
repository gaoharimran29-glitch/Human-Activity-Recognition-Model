import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort
import os

# =========================
# LOAD FILES
# =========================

print("\nLoading models...")

model = joblib.load("models/lightgbm_model.pkl")

with open("quantized_models/thresholds.json") as f:
    thresholds = np.array(json.load(f))

with open("quantized_models/feature_columns.json") as f:
    feature_cols = json.load(f)

with open("quantized_models/label_names.json") as f:
    label_names = json.load(f)

print("Models loaded.")


# =========================
# LOAD SAMPLE DATA
# =========================

df = pd.read_csv("Cleaned_production_data.csv")

sample = df[feature_cols].sample(1).iloc[0]
print("\nINPUT FEATURES")
print(sample)


# =========================
# PYTHON MODEL PREDICTION
# =========================

print("\n--- Python Model Prediction ---")

X_df = pd.DataFrame([sample.values], columns=feature_cols)
X_np = X_df.values.astype(np.float32)

probs = np.array([
    est.predict_proba(X_df)[:,1]
    for est in model.estimators_
]).T

pred = (probs > thresholds).astype(int)

python_preds = []

for i in range(len(label_names)):
    if pred[0][i] == 1:
        python_preds.append(label_names[i])

print("Predicted Activities:")
print(python_preds)

# =========================
# QUANTIZED ONNX PREDICTION
# =========================

print("\n--- Quantized ONNX Model Prediction ---")

sessions = []

quant_folder = "quantized_models"

for i in range(len(label_names)):

    model_path = os.path.join(
        quant_folder,
        f"label_model_{i+1}_quant.onnx"
    )

    session = ort.InferenceSession(model_path)
    sessions.append(session)

onnx_preds = []

for i, session in enumerate(sessions):

    input_name = session.get_inputs()[0].name

    outputs = session.run(None, {input_name: X_np})

    prob = outputs[1][0][1]

    if prob > thresholds[i]:
        onnx_preds.append(label_names[i])

print("Quantized Model Predicted Activities:")
print(onnx_preds)


# =========================
# VERIFY MATCH
# =========================

print("\n--- Prediction Check ---")

if set(python_preds) == set(onnx_preds):
    print("SUCCESS: Quantized models match Python predictions")
else:
    print("WARNING: Predictions differ")
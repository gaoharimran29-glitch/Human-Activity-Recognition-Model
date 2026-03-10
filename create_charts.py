# ======================================================
# DATA VISUALIZATION FOR MULTI-LABEL ACTIVITY DATASET
# ======================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================
# CREATE PLOTS DIRECTORY
# ======================================================

os.makedirs("plots", exist_ok=True)

# ======================================================
# LOAD DATA
# ======================================================

df = pd.read_csv("Cleaned_production_data.csv")

# ======================================================
# LABELS YOU SELECTED
# ======================================================

selected_labels = [
'label:LYING_DOWN',
'label:SITTING',
'label:OR_standing',
'label:FIX_walking',
'label:FIX_running',
'label:STROLLING',
'label:STAIRS_-_GOING_UP',
'label:STAIRS_-_GOING_DOWN',
'label:BICYCLING',
'label:IN_A_CAR',
'label:ON_A_BUS',
'label:DRIVE_-_I_M_THE_DRIVER',
'label:DRIVE_-_I_M_A_PASSENGER',
'label:SLEEPING',
'label:OR_exercise',
'label:AT_THE_GYM',
'label:COOKING',
'label:CLEANING',
'label:DOING_LAUNDRY',
'label:WASHING_DISHES',
'label:EATING',
'label:WATCHING_TV',
'label:SURFING_THE_INTERNET',
'label:IN_CLASS',
'label:IN_A_MEETING',
'label:LAB_WORK',
'label:COMPUTER_WORK'
]

feature_cols = [c for c in df.columns if c not in selected_labels]

X = df[feature_cols]
y = df[selected_labels]

print("Feature shape:", X.shape)
print("Label shape:", y.shape)

# ======================================================
# 1️⃣ LABEL FREQUENCY BAR CHART
# ======================================================

label_counts = y.sum().sort_values(ascending=False)

plt.figure(figsize=(12,6))

label_counts.plot(kind="bar")

plt.title("Label Frequency Distribution")
plt.xlabel("Activity Labels")
plt.ylabel("Number of Samples")

plt.xticks(rotation=75)

plt.tight_layout()

plt.savefig("plots/label_frequency_distribution.png")
plt.close()

print("Saved: plots/label_frequency_distribution.png")

# ======================================================
# 2️⃣ TOP 15 MOST COMMON ACTIVITIES
# ======================================================

plt.figure(figsize=(10,6))

label_counts.head(15).plot(kind="bar", color="green")

plt.title("Top 15 Most Frequent Activities")

plt.xlabel("Activity")
plt.ylabel("Count")

plt.xticks(rotation=60)

plt.tight_layout()

plt.savefig("plots/top15_activities.png")
plt.close()

print("Saved: plots/top15_activities.png")

# ======================================================
# 3️⃣ MULTI-LABEL COUNT PER SAMPLE
# ======================================================

labels_per_sample = y.sum(axis=1)

plt.figure(figsize=(8,6))

plt.hist(labels_per_sample, bins=15)

plt.title("Number of Activities per Sample")

plt.xlabel("Activities per Sample")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig("plots/multilabel_distribution.png")
plt.close()

print("Saved: plots/multilabel_distribution.png")

# ======================================================
# 4️⃣ LABEL CORRELATION HEATMAP
# ======================================================

corr = y.corr()

plt.figure(figsize=(12,10))

sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0
)

plt.title("Label Correlation Heatmap")

plt.tight_layout()

plt.savefig("plots/label_correlation_heatmap.png")
plt.close()

print("Saved: plots/label_correlation_heatmap.png")

# ======================================================
# 5️⃣ FEATURE CORRELATION HEATMAP
# ======================================================

feature_corr = X.corr()

plt.figure(figsize=(12,10))

sns.heatmap(
    feature_corr,
    cmap="viridis"
)

plt.title("Sensor Feature Correlation")

plt.tight_layout()

plt.savefig("plots/feature_correlation_heatmap.png")
plt.close()

print("Saved: plots/feature_correlation_heatmap.png")

# ======================================================
# 6️⃣ FEATURE DISTRIBUTION (FIRST 6 FEATURES)
# ======================================================

sample_features = feature_cols[:6]

for feature in sample_features:

    plt.figure()

    sns.histplot(X[feature], bins=50, kde=True)

    plt.title(f"Distribution of {feature}")

    plt.tight_layout()

    safe_feature = feature.replace(":", "_").replace("/", "_")

    plt.savefig(f"plots/{safe_feature}_distribution.png")

    plt.close()

# ======================================================
# DONE
# ======================================================

print("All plots generated successfully.")
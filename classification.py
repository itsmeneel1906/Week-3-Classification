# WEEK 3: CLASSIFICATION
# Predict cancelled transactions using two classifiers

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)

# 1. Load dataset
df = pd.read_csv("C:\\Users\\Neel\\OneDrive\\Desktop\\Week 3 - Classification\\cleaned_online_retail.csv")

# 2. Prepare target variable
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

cancelled = df["IsCancelled"].astype(str).str.lower().str.strip()
df["IsCancelled"] = cancelled.isin(["true", "1", "yes", "y"]).astype(int)

df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])

# 3. Feature engineering
df["Month"] = df["InvoiceDate"].dt.month
df["Weekday"] = df["InvoiceDate"].dt.dayofweek
df["Hour"] = df["InvoiceDate"].dt.hour

# Avoid leakage: do not use InvoiceNo, LineAmount or target
X = df[["Quantity", "UnitPrice", "Month",
        "Weekday", "Hour", "Country"]]
y = df["IsCancelled"]

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Preprocessing
numeric = ["Quantity", "UnitPrice", "Month", "Weekday", "Hour"]
categorical = ["Country"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# 6. Train two classifiers
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

results = []
predictions = {}

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    probability = pipeline.predict_proba(X_test)[:, 1]

    predictions[name] = pred

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1 Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probability),
        "PR-AUC": average_precision_score(y_test, probability)
    })

    print("\n", name)
    print(classification_report(
        y_test, pred, target_names=["Not Cancelled", "Cancelled"],
        zero_division=0
    ))

# 7. Compare models
comparison = pd.DataFrame(results)
print("\nMODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

comparison.to_csv("C:\\Users\\Neel\\OneDrive\\Desktop\\Week 3 - Classification\\classification_comparison.csv", index=False)

# 8. Plot metric comparison
comparison.set_index("Model")[
    ["Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]
].plot(kind="bar", figsize=(10, 5))

plt.title("Classification Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("classification_comparison.png")
plt.show()

# 9. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, name in zip(axes, models.keys()):
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Not Cancelled", "Cancelled"],
        yticklabels=["Not Cancelled", "Cancelled"]
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("classification_confusion_matrices.png")
plt.show()

# 10. Identify the best model using F1 score
best_row_index = comparison["F1 Score"].to_numpy().argmax()
best = comparison.iloc[best_row_index]

print("\nBEST MODEL:", best["Model"])
print("F1 Score:", round(best["F1 Score"], 4))
print("\nClassification task completed!")
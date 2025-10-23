# Full script (same content as executed)
# See the notebook run for outputs/plots.
# Save as creditcard_fraud_notebook.py or paste into a Jupyter cell.

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

DATA_PATH = "creditcard.csv"

if os.path.exists(DATA_PATH):
    print("Loading 'creditcard.csv' from working directory...")
    df = pd.read_csv(DATA_PATH)
    source = "file"
else:
    print("creditcard.csv not found — generating a smaller synthetic imbalanced dataset for demo...")
    X, y = make_classification(
        n_samples=20000, n_features=30, n_informative=10, n_redundant=10,
        n_clusters_per_class=2, weights=[0.9975], flip_y=0.001, random_state=42
    )
    col_names = [f"V{i}" for i in range(1, 29)]
    extra = ["Amount", "Time"]
    df = pd.DataFrame(X, columns=col_names + ["Extra1", "Extra2"][:(X.shape[1]-28)])
    if df.shape[1] >= 30:
        df = df.iloc[:, :30]
    df.columns = list(col_names) + extra
    df["Class"] = y
    source = "synth_small"

print(f"Data source: {source}; shape: {df.shape}")
print("Class distribution:")
print(df["Class"].value_counts())

df = df.copy()
if "Amount" in df.columns:
    df["Amount_log1p"] = np.log1p(np.abs(df["Amount"]))
if "Time" in df.columns:
    df["Hour"] = (df["Time"] // 3600) % 24
if "Time" in df.columns:
    df = df.drop(columns=["Time"])

X = df.drop(columns=["Class"])
y = df["Class"].astype(int)
X = X.fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)
    else:
        y_proba = None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    print(f"\n=== Evaluation: {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-score: {f1:.4f}")
    if auc is not None:
        print(f"ROC AUC: {auc:.4f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred, digits=4))

    return {"name": name, "model": model, "y_pred": y_pred, "y_proba": y_proba,
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}

models = {}

print("\nTraining Logistic Regression (class_weight='balanced')...")
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train, y_train)
models["LogisticRegression"] = lr

print("Training Random Forest (50 trees, n_jobs=1, class_weight='balanced')...")
rf = RandomForestClassifier(n_estimators=50, class_weight='balanced', n_jobs=1, random_state=42)
rf.fit(X_train, y_train)
models["RandomForest"] = rf

results = []
for name, model in models.items():
    res = evaluate_model(name, model, X_test, y_test)
    results.append(res)

metrics_df = pd.DataFrame([{
    "model": r["name"],
    "accuracy": r["accuracy"],
    "precision": r["precision"],
    "recall": r["recall"],
    "f1": r["f1"],
    "roc_auc": r["auc"]
} for r in results]).sort_values("f1", ascending=False).reset_index(drop=True)

print("\nMetrics:\n", metrics_df.to_string(index=False))

best = results[0]
for r in results:
    if r["f1"] > best["f1"]:
        best = r

best_model = best["model"]
best_name = best["name"]
print(f"\nBest model by F1: {best_name}")

cm = confusion_matrix(y_test, best["y_pred"])
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest')
plt.title(f'Confusion matrix - {best_name}')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.grid(False)
plt.colorbar()
plt.xticks([0, 1])
plt.yticks([0, 1])
for (i, j), val in np.ndenumerate(cm):
    plt.text(j, i, int(val), ha='center', va='center')
plt.show()

plt.figure(figsize=(7, 6))
for r in results:
    if r["y_proba"] is None:
        continue
    fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
    plt.plot(fpr, tpr, label=f"{r['name']} (AUC={r['auc']:.4f})")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.title("ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(False)
plt.show()

if "RandomForest" in models:
    rf_model = models["RandomForest"]
    importances = rf_model.feature_importances_
    feat_names = X.columns.tolist()
    fi_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False).head(20)
    print("\nTop 20 feature importances:\n", fi_df.head(20).to_string(index=False))

    plt.figure(figsize=(8, 5))
    top = fi_df.head(10).iloc[::-1]
    plt.barh(range(len(top)), top["importance"])
    plt.yticks(range(len(top)), top["feature"])
    plt.title("Top 10 feature importances - RandomForest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()

metrics_df.to_csv("/mnt/data/credit_fraud_metrics.csv", index=False)
print("Saved evaluation metrics to /mnt/data/credit_fraud_metrics.csv")

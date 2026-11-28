"""
train_model.py — CyberGuard
-----------------------------
Trains a K-Nearest Neighbors classifier on the phishing URL dataset.

Steps:
  1. Load and inspect the dataset
  2. Remove duplicates and missing values
  3. Extract numerical features from every URL
  4. Scale features with StandardScaler
  5. Split into training and test sets
  6. Train KNN for several values of k and pick the best one
  7. Evaluate using accuracy, precision, recall, F1, confusion matrix
  8. Save the trained model and scaler to disk

Run:
    python train_model.py
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

from feature_extraction import extract_features, get_feature_names

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_PATH = "dataset/phishing_urls.csv"
MODEL_DIR    = "model"
MODEL_PATH   = os.path.join(MODEL_DIR, "knn_model.pkl")
SCALER_PATH  = os.path.join(MODEL_DIR, "scaler.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")


def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV and perform basic validation."""
    print(f"\n[1/6] Loading dataset from: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Run:  python generate_dataset.py\n"
            "or place your own CSV with columns 'url' and 'label' there."
        )

    df = pd.read_csv(path)
    print(f"      Loaded {len(df)} rows, columns: {list(df.columns)}")

    # ── Validate required columns ──────────────────────────────────────────
    if "url" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must have 'url' and 'label' columns.")

    # ── Drop rows with missing values ──────────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["url", "label"])
    df = df[df["url"].astype(str).str.strip() != ""]
    after = len(df)
    if before != after:
        print(f"      Removed {before - after} rows with missing/empty values.")

    # ── Remove duplicate URLs ──────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    after = len(df)
    if before != after:
        print(f"      Removed {before - after} duplicate URLs.")

    # ── Normalise labels to integers 0 / 1 ────────────────────────────────
    df["label"] = df["label"].astype(int)

    # ── Class distribution ─────────────────────────────────────────────────
    counts = df["label"].value_counts()
    legit  = counts.get(1, 0)
    phish  = counts.get(0, 0)
    print(f"      Legitimate (1): {legit}   |   Phishing (0): {phish}")

    return df


def build_feature_matrix(df: pd.DataFrame):
    """Extract features for every URL in the dataframe."""
    print("\n[2/6] Extracting features from URLs …")

    X_rows = []
    y_labels = []
    skipped = 0

    for idx, row in df.iterrows():
        url = str(row["url"]).strip()
        label = int(row["label"])
        try:
            features = extract_features(url)
            X_rows.append(features)
            y_labels.append(label)
        except Exception:
            skipped += 1

    if skipped:
        print(f"      Skipped {skipped} URLs due to parsing errors.")

    X = np.array(X_rows, dtype=float)
    y = np.array(y_labels, dtype=int)

    feature_names = get_feature_names()
    print(f"      Feature matrix shape: {X.shape}")
    print(f"      Features: {feature_names}")

    return X, y


def scale_features(X_train, X_test):
    """Fit a StandardScaler on training data and transform both sets."""
    print("\n[3/6] Scaling features with StandardScaler …")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("      Scaling done.  Mean ≈ 0, Std ≈ 1 for all features.")
    return scaler, X_train_scaled, X_test_scaled


def find_best_k(X_train, y_train, X_test, y_test, k_values=None):
    """
    Train KNN for each k value and return the k with the best F1-score.
    Also prints a comparison table.
    """
    if k_values is None:
        k_values = [1, 3, 5, 7, 9, 11, 15]

    print("\n[4/6] Comparing k values …")
    print(f"{'k':>4}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
    print("-" * 48)

    best_k    = 5
    best_f1   = 0.0
    k_results = []

    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)

        print(f"{k:>4}  {acc:>10.4f}  {prec:>10.4f}  {rec:>8.4f}  {f1:>8.4f}")
        k_results.append({"k": k, "accuracy": acc, "precision": prec,
                           "recall": rec, "f1": f1})

        if f1 > best_f1:
            best_f1 = f1
            best_k  = k

    print(f"\n      Best k = {best_k}  (F1 = {best_f1:.4f})")
    return best_k, k_results


def train_final_model(X_train, y_train, X_test, y_test, best_k: int):
    """Train the final KNN with the chosen k and return full metrics."""
    print(f"\n[5/6] Training final KNN model (k={best_k}) …")

    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    print(f"\n  ┌─────────────────────────────┐")
    print(f"  │  Final Model Evaluation     │")
    print(f"  │  k = {best_k:<4}                   │")
    print(f"  ├─────────────────────────────┤")
    print(f"  │  Accuracy  : {acc:.4f}        │")
    print(f"  │  Precision : {prec:.4f}        │")
    print(f"  │  Recall    : {rec:.4f}        │")
    print(f"  │  F1-Score  : {f1:.4f}        │")
    print(f"  └─────────────────────────────┘")
    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
    print(f"              Pred 0   Pred 1")
    print(f"  Actual 0  [ {cm[0][0]:>5}  {cm[0][1]:>5} ]   (phishing)")
    print(f"  Actual 1  [ {cm[1][0]:>5}  {cm[1][1]:>5} ]   (legitimate)")

    metrics = {
        "k": best_k,
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1_score":  round(f1,   4),
        "confusion_matrix": cm,
        "train_size": len(X_train),
        "test_size":  len(X_test),
    }

    return knn, metrics


def save_model(knn, scaler, metrics, k_results):
    """Persist the model, scaler, and metrics to disk."""
    print(f"\n[6/6] Saving model and scaler …")
    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(knn, f)
    print(f"      Model  → {MODEL_PATH}")

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"      Scaler → {SCALER_PATH}")

    metrics["k_comparison"] = k_results
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"      Metrics→ {METRICS_PATH}")


def main():
    print("=" * 56)
    print("  CyberGuard — KNN Model Training")
    print("=" * 56)

    # 1. Load data
    df = load_dataset(DATASET_PATH)

    # 2. Features
    X, y = build_feature_matrix(df)

    # 3. Train / test split (80 % train, 20 % test)
    #    random_state=42 makes the split reproducible
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n      Train samples : {len(X_train)}")
    print(f"      Test  samples : {len(X_test)}")

    # 4. Scale
    scaler, X_train_sc, X_test_sc = scale_features(X_train, X_test)

    # 5. Find best k
    best_k, k_results = find_best_k(X_train_sc, y_train, X_test_sc, y_test)

    # 6. Train final model
    knn, metrics = train_final_model(
        X_train_sc, y_train, X_test_sc, y_test, best_k
    )

    # 7. Save
    save_model(knn, scaler, metrics, k_results)

    print("\n  Training complete! You can now launch the web app:")
    print("      python app.py")
    print("=" * 56)


if __name__ == "__main__":
    main()

"""
app.py — CyberGuard Flask Backend
-----------------------------------
Runs the web server, loads the trained KNN model,
and provides API endpoints for the frontend.

Run:
    python app.py
Then open:  http://127.0.0.1:5000
"""

import os
import json
import pickle
import datetime
from flask import Flask, render_template, request, jsonify
from feature_extraction import extract_features, get_feature_names, get_feature_descriptions

# ── App configuration ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "cyberguard-secret-2024"   # used for session cookies

# ── File paths ────────────────────────────────────────────────────────────────
MODEL_PATH   = "model/knn_model.pkl"
SCALER_PATH  = "model/scaler.pkl"
METRICS_PATH = "model/metrics.json"

# ── In-memory session history ─────────────────────────────────────────────────
# This list stores every URL analysed during the current server session.
# It resets when the server restarts — no database required.
analysis_history = []

# ── Load model at startup ─────────────────────────────────────────────────────
knn_model = None
scaler    = None
metrics   = {}


def load_model():
    """
    Load the trained KNN model and scaler from disk.
    Returns True on success, False if files are missing.
    """
    global knn_model, scaler, metrics

    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("[WARNING] Model files not found. Run: python train_model.py")
        return False

    with open(MODEL_PATH, "rb") as f:
        knn_model = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)

    print(f"[OK] Model loaded  (k={metrics.get('k', '?')}, "
          f"accuracy={metrics.get('accuracy', '?')})")
    return True


model_loaded = load_model()

# ── Auto-train if model is missing (needed for cloud deployment) ──────────────
if not model_loaded:
    print("[INFO] Model not found — running auto-training for deployment…")
    try:
        from generate_dataset import generate_dataset
        import train_model as tm

        # Generate dataset if missing
        if not os.path.exists("dataset/phishing_urls.csv"):
            generate_dataset()

        # Run the full training pipeline
        df = tm.load_dataset("dataset/phishing_urls.csv")
        X, y = tm.build_feature_matrix(df)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        scaler_obj, X_train_sc, X_test_sc = tm.scale_features(X_train, X_test)
        best_k, k_results = tm.find_best_k(X_train_sc, y_train, X_test_sc, y_test)
        knn_obj, metrics_obj = tm.train_final_model(X_train_sc, y_train, X_test_sc, y_test, best_k)
        tm.save_model(knn_obj, scaler_obj, metrics_obj, k_results)

        model_loaded = load_model()
        print("[OK] Auto-training complete.")
    except Exception as e:
        print(f"[ERROR] Auto-training failed: {e}")


# ── Helper: classify a URL ────────────────────────────────────────────────────
def analyse_url(url: str) -> dict:
    """
    Extract features, run KNN prediction, and build a result dict.

    Returns
    -------
    dict with keys:
        url, label, risk_level, features, feature_names,
        feature_descriptions, neighbor_votes, timestamp
    """
    # Feature extraction
    raw_features = extract_features(url)
    names        = get_feature_names()
    descriptions = get_feature_descriptions()

    # Scale features
    import numpy as np
    X = np.array(raw_features, dtype=float).reshape(1, -1)
    X_scaled = scaler.transform(X)

    # KNN prediction
    prediction = knn_model.predict(X_scaled)[0]        # 0 = phishing, 1 = legit

    # Neighbor vote distribution
    # kneighbors returns distances and indices of the k nearest neighbors
    distances, indices = knn_model.kneighbors(X_scaled)
    neighbor_labels = knn_model._y[indices[0]]
    phishing_votes  = int(sum(1 for lbl in neighbor_labels if lbl == 0))
    legit_votes     = int(sum(1 for lbl in neighbor_labels if lbl == 1))
    total_votes     = phishing_votes + legit_votes

    # Risk level
    phish_ratio = phishing_votes / total_votes if total_votes > 0 else 0

    if phish_ratio >= 0.7:
        risk_level = "phishing"
    elif phish_ratio >= 0.4:
        risk_level = "suspicious"
    else:
        risk_level = "legitimate"

    # Build feature list for the UI
    feature_list = []
    for name, value, desc in zip(names, raw_features, descriptions.values()):
        feature_list.append({
            "name":  name,
            "value": value,
            "description": desc,
        })

    result = {
        "url":          url,
        "label":        int(prediction),
        "risk_level":   risk_level,
        "phish_votes":  phishing_votes,
        "legit_votes":  legit_votes,
        "total_votes":  total_votes,
        "features":     feature_list,
        "timestamp":    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    return result


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Dashboard page — session summary and history."""
    total  = len(analysis_history)
    legit  = sum(1 for r in analysis_history if r["risk_level"] == "legitimate")
    suspicious = sum(1 for r in analysis_history if r["risk_level"] == "suspicious")
    phishing   = sum(1 for r in analysis_history if r["risk_level"] == "phishing")
    recent = analysis_history[-10:][::-1]   # last 10, newest first

    return render_template(
        "index.html",
        total=total,
        legit=legit,
        suspicious=suspicious,
        phishing=phishing,
        recent=recent,
        model_loaded=model_loaded,
        accuracy=metrics.get("accuracy", "N/A"),
    )


@app.route("/scanner")
def scanner():
    """URL scanner page."""
    return render_template("scanner.html", model_loaded=model_loaded)


@app.route("/machine_learning")
def machine_learning():
    """Machine learning explanation page with real metrics."""
    return render_template(
        "machine_learning.html",
        metrics=metrics,
        model_loaded=model_loaded,
    )


@app.route("/statistics")
def statistics():
    """Statistics page."""
    total    = len(analysis_history)
    legit    = sum(1 for r in analysis_history if r["risk_level"] == "legitimate")
    suspicious = sum(1 for r in analysis_history if r["risk_level"] == "suspicious")
    phishing   = sum(1 for r in analysis_history if r["risk_level"] == "phishing")

    return render_template(
        "statistics.html",
        history=analysis_history[::-1],
        total=total,
        legit=legit,
        suspicious=suspicious,
        phishing=phishing,
        metrics=metrics,
        model_loaded=model_loaded,
    )


@app.route("/about")
def about():
    """About page."""
    return render_template("about.html", metrics=metrics, model_loaded=model_loaded)


# ── API endpoints ──────────────────────────────────────────────────────────────

@app.route("/api/analyse", methods=["POST"])
def api_analyse():
    """
    POST /api/analyse
    Body (JSON): { "url": "https://example.com" }
    Returns: analysis result as JSON
    """
    if not model_loaded:
        return jsonify({
            "error": "Model not loaded. Run: python train_model.py"
        }), 503

    data = request.get_json(silent=True)
    if not data or "url" not in data:
        return jsonify({"error": "No URL provided."}), 400

    url = str(data["url"]).strip()

    if not url:
        return jsonify({"error": "URL cannot be empty."}), 400

    if len(url) > 2048:
        return jsonify({"error": "URL too long (max 2048 characters)."}), 400

    try:
        result = analyse_url(url)
        analysis_history.append(result)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    """Return full analysis history as JSON."""
    return jsonify(analysis_history[::-1])


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    """Return model evaluation metrics as JSON."""
    if not metrics:
        return jsonify({"error": "Metrics not available. Train the model first."}), 404
    return jsonify(metrics)


@app.route("/api/stats", methods=["GET"])
def api_stats():
    """Return session statistics as JSON."""
    total    = len(analysis_history)
    legit    = sum(1 for r in analysis_history if r["risk_level"] == "legitimate")
    suspicious = sum(1 for r in analysis_history if r["risk_level"] == "suspicious")
    phishing   = sum(1 for r in analysis_history if r["risk_level"] == "phishing")
    return jsonify({
        "total": total,
        "legitimate": legit,
        "suspicious": suspicious,
        "phishing": phishing,
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  CyberGuard — Starting Web Server")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, port=5000)

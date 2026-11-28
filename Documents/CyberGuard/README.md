# CyberGuard — AI Phishing Detection System

A high-school cybersecurity research project demonstrating a complete machine learning pipeline: a real KNN model trained on URL data, connected to a professional dark-themed web dashboard.

---

## Problem Statement

Phishing URLs are one of the most common entry points for cyber attacks. Users are tricked into visiting fake sites that look legitimate. CyberGuard analyses the structural properties of a URL using machine learning to estimate whether it may be phishing, suspicious, or likely legitimate.

## Objectives

- Implement a real KNN classifier using scikit-learn
- Extract meaningful numerical features from URL text
- Evaluate the model with standard ML metrics
- Build a professional web dashboard to display results
- Explain how the system works at a level suitable for a school presentation

---

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python 3, Flask |
| ML algorithm | KNeighborsClassifier (scikit-learn) |
| Data processing | pandas, NumPy |
| Feature scaling | StandardScaler |
| Frontend | HTML5, CSS3, JavaScript |
| Charts | Chart.js |
| Model storage | pickle |

---

## Project Structure

```
CyberGuard/
├── app.py                  Flask web server + API endpoints
├── train_model.py          Dataset loading, feature extraction, KNN training
├── feature_extraction.py   URL feature extractor (12 features)
├── generate_dataset.py     Synthetic dataset generator (used if no real CSV)
├── test_cyberguard.py      Unit tests
├── requirements.txt
├── README.md
│
├── dataset/
│   └── phishing_urls.csv   Training data (generated or external)
│
├── model/
│   ├── knn_model.pkl       Trained KNN model
│   ├── scaler.pkl          Fitted StandardScaler
│   └── metrics.json        Evaluation results
│
├── templates/
│   ├── base.html
│   ├── index.html          Dashboard
│   ├── scanner.html        URL Scanner
│   ├── machine_learning.html  ML explanation + metrics
│   ├── statistics.html     History + charts
│   └── about.html          Project info
│
└── static/
    ├── css/style.css
    └── js/main.js
```

---

## Installation

### Requirements
- Python 3.10 or higher
- Windows 10/11 (also works on macOS/Linux)

### Step 1 — Clone or download the project

Place the `CyberGuard` folder anywhere on your computer.

### Step 2 — Open a terminal in the project folder

```powershell
cd C:\path\to\CyberGuard
```

### Step 3 — Create a virtual environment (recommended)

```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 4 — Install dependencies

```powershell
pip install -r requirements.txt
```

---

## Dataset

### Option A — Use the included generator (easiest)

```powershell
python generate_dataset.py
```

This creates `dataset/phishing_urls.csv` with 4000 URLs (2000 legitimate, 2000 phishing) built from real-world phishing URL templates.

### Option B — Use a real external dataset

Place any CSV with columns `url` and `label` (1 = legitimate, 0 = phishing) at `dataset/phishing_urls.csv`.

Recommended sources:
- [PhiUSIIL Phishing URL Dataset — UCI ML Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website+dataset)
- [PhishTank](https://www.phishtank.com/developer_info.php) (free registration)
- [Shreya Gopal — GitHub](https://github.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques) (5urldata.csv)

---

## Training the Model

```powershell
python train_model.py
```

This will:
1. Load and validate the dataset
2. Extract 12 features from every URL
3. Scale features with StandardScaler
4. Split data 80/20 (train/test)
5. Try k values: 1, 3, 5, 7, 9, 11, 15
6. Select the k with the best F1-score
7. Print accuracy, precision, recall, F1-score, and confusion matrix
8. Save `model/knn_model.pkl`, `model/scaler.pkl`, `model/metrics.json`

---

## Running the Website

```powershell
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

---

## Running Tests

```powershell
python test_cyberguard.py
```

Tests cover:
- 17 feature extraction tests (valid, invalid, edge cases)
- Model loading and prediction
- All 5 Flask page routes
- API endpoints with valid and invalid inputs

---

## KNN Algorithm Explained

K-Nearest Neighbors works by storing all training examples. When a new URL arrives:

1. Convert the URL into 12 numbers (features).
2. Scale them so no single feature dominates by magnitude.
3. Compute the Euclidean distance from this URL to every training example.
4. Find the k closest examples.
5. Majority class vote among those k neighbors = prediction.

The model never "opens" the URL — it only reads the text of the URL string.

---

## Extracted Features

| # | Feature | Why it matters |
|---|---------|----------------|
| 0 | URL Length | Phishing URLs are often unusually long |
| 1 | Dot Count | Too many dots can indicate subdomain abuse |
| 2 | Hyphen Count | Hyphens are used to mimic real domains |
| 3 | Digit Count | High digit counts suggest IP obfuscation |
| 4 | Subdomain Count | Legit sites rarely have more than one subdomain |
| 5 | HTTPS Present | Absence raises risk (but presence ≠ safe) |
| 6 | IP Address Used | Bare IP instead of domain is a strong phishing signal |
| 7 | Special Char Count | Unusual characters obscure the destination |
| 8 | Suspicious Word Count | Keywords like "login", "verify", "account" |
| 9 | @ Symbol Present | Hides real destination from most browsers |
| 10 | Parameter Count | Many params can obscure the actual URL |
| 11 | Hostname Length | Very long hostnames are abnormal |

---

## Limitations

- CyberGuard analyses URL text only. It does not load, render, or interact with the page.
- HTTPS does not guarantee a site is safe. Phishing sites commonly use HTTPS.
- Short URLs (bit.ly, tinyurl, etc.) hide the actual destination and may not be caught.
- Performance depends on how representative the training data is.
- This is an educational tool. Do not use it as a sole security measure in production.

---

## Model Evaluation Results

Results are saved to `model/metrics.json` after training. Example output with the synthetic dataset:

```
Accuracy  : ~0.97
Precision : ~0.97
Recall    : ~0.97
F1-Score  : ~0.97
```

Actual results depend on the dataset and the random seed used in train/test splitting.

---

## Dataset Source Documentation

The default dataset is generated by `generate_dataset.py` and is based on well-documented phishing URL patterns described in academic literature. It is intended for educational demonstration only.

For research requiring real-world data, use the sources listed in the Dataset section above.

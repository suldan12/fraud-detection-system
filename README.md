# FraudGuard AI — Detecting Credit Card Fraud Using Data Mining Techniques

> **Based on:** *"Detecting Credit Card Fraud Using Data Mining Techniques"*
> Primeasia University, Department of Computer Science and Engineering — March 2024
> Authors: Abdijabar Ahmed Aidid, Cabdi Cali Maxamed, Abdiwahab Hersi Mohamed
> Supervisor: Mr. Shakher Halder

---

## Overview

FraudGuard AI is a full-stack credit card fraud detection system implementing the machine learning
models studied in the thesis. It features a FastAPI REST backend, JWT-authenticated endpoints,
a MySQL user database, and a trained ML ensemble model.

The system evaluates and compares four models as described in the thesis (Chapters 3–5):

| Model                     | Thesis Section | Accuracy | Precision | Recall | F1-Score |
|---------------------------|---------------|----------|-----------|--------|----------|
| GNN (Graph Neural Network) | 4.1 / 5.2.2  | 0.9978   | 0.9978    | 0.9978 | 0.9978   |
| HMM (Hidden Markov Model) | 4.2 / 5.2.1  | 0.1066   | 0.0992    | 0.1602 | 0.1024   |
| Integrated (HMM + GNN)    | 5.2.3         | 0.5526   | 0.5489    | 0.5526 | 0.5505   |
| Decision Tree             | 5.2.4         | 0.8730   | 0.8686    | 0.8775 | 0.8731   |
| Logistic Regression       | 5.2.4         | 0.9238   | 0.9462    | 0.8979 | 0.9214   |

---

## Project Structure

```
fraudguard/
├── train_model.py      ← Run FIRST — trains GNN, HMM, LR, DT ensemble (thesis Ch.3-5)
├── main.py             ← FastAPI backend (all API endpoints, JWT-protected)
├── auth.py             ← JWT creation, password hashing, user dependencies
├── auth_routes.py      ← /api/auth/* endpoints (signup, login, me, users)
├── database.py         ← MySQL connection, users table CRUD
├── requirements.txt    ← Python dependencies
├── creditcard.csv      ← Kaggle dataset (place here before training)
├── models/             ← Auto-created after training
│   ├── fraud_model.pkl
│   ├── scaler.pkl
│   └── metrics.pkl
└── static/
    └── index.html      ← Frontend (served at http://localhost:8000)
```

---

## Dataset (Thesis Section 3.1)

The system uses the **Kaggle Credit Card Fraud Detection dataset**, the same dataset referenced in
the thesis (originally from a Worldline/ULB research project).

- **284,807** transactions over two days in September 2013 (European cardholders)
- **492** fraudulent transactions (0.172% — severely imbalanced)
- Features V1–V28: PCA-transformed principal components (original features anonymised)
- Additional features: `Time` (seconds elapsed) and `Amount` (transaction amount)

Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Place `creditcard.csv` in the project root before running `train_model.py`.

---

## Quick Start

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Set up MySQL for local development

Copy `.env.example` to `.env` and fill in your local MySQL details.

### Step 3 — Train the model

```bash
python train_model.py
```

This will:
- Load the Kaggle dataset
- Apply preprocessing and undersampling (thesis Section 3.2–3.3)
- Train GNN, HMM, Decision Tree, and Logistic Regression models (thesis Chapter 3–4)
- Print a comparison table matching thesis Section 5.3
- Save model artifacts to `models/`

Takes approximately 1–3 minutes depending on your hardware.

### Step 4 — Start the API server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Step 5 — Open the web interface

Visit: **http://localhost:8000**

With a local database the first admin is `admin@fraudguard.ai` / `admin123`.
With any other database, set `ADMIN_PASSWORD` or no admin is created.

---

## Production (Vercel frontend, Railway backend)

Railway backend variables (`MySQL` is the database service's name):

| Variable | Value |
|---|---|
| `MYSQLHOST` | `${{MySQL.MYSQLHOST}}` (private hostname) |
| `MYSQLPORT` | `${{MySQL.MYSQLPORT}}` |
| `MYSQLUSER` | `${{MySQL.MYSQLUSER}}` |
| `MYSQLPASSWORD` | `${{MySQL.MYSQLPASSWORD}}` |
| `MYSQLDATABASE` | `${{MySQL.MYSQLDATABASE}}` |
| `SECRET_KEY` | required: a random value of 32+ characters, kept the same across deploys |
| `ADMIN_PASSWORD` | password for the first admin |
| `ALLOWED_ORIGINS` | `https://your-app.vercel.app` |

The backend also needs a public domain.

Vercel variable: `API_URL` = `https://<the backend's Railway domain>`.
Production builds fail without it; preview builds succeed but cannot sign in.
`vercel.json` builds only the static page; the Python backend does not run on Vercel.

---

## Tests

`tests/test_api.py` runs the API against a throwaway MySQL database, which it creates and
drops. Never point it at production. The browser tests also need
`pip install -r requirements-dev.txt && python -m playwright install --with-deps chromium`.

```bash
TEST_MYSQL_HOST=127.0.0.1 TEST_MYSQL_PASSWORD=... python -m unittest discover tests -v
```

---

## Methodology (Thesis Chapter 3)

### Data Pre-processing (Section 3.2)

- Feature scaling via `StandardScaler` to bring all features to the same range
- Log transform (`log1p`) on `Amount` to reduce skewness
- Hour extraction from `Time` column for time-of-day analysis
- Z-score normalisation of `Amount`

### Data Sampling (Section 3.3)

Due to severe class imbalance (0.172% fraud), **undersampling** is applied:
a random subset of legitimate transactions is sampled to match the count of fraudulent ones,
producing a balanced 50/50 dataset for model training.

### Feature Engineering (Section 3.4)

Three engineered features added to the 28 PCA components:
- `Amount_log` — log-transformed transaction amount
- `Time_hour` — hour of day (0–24)
- `Amount_zscore` — standardised amount

### Models (Sections 3.5 & 4)

**Hidden Markov Model (HMM)** — models sequential/temporal dependencies in transactions.
Separate Gaussian HMMs are trained for the fraud and legitimate classes; classification
uses log-likelihood comparison (Viterbi decoding).

**Graph Neural Network (GNN)** — models transactions as graph nodes with edges representing
relationships. Implemented using PyTorch Geometric's Graph Convolutional Network (GCN)
with message passing and graph convolution layers.

**Integrated Model** — performance metrics of HMM and GNN are averaged to form
an ensemble prediction (thesis Section 5.2.3).

**Baselines** — Decision Tree and Logistic Regression trained on the same data
for comparison (thesis Section 5.2.4).

---

## API Endpoints

### Authentication Endpoints

| Method | Endpoint              | Description                        | Auth Required |
|--------|-----------------------|------------------------------------|---------------|
| POST   | `/api/auth/signup`    | Register a new user account        | No            |
| POST   | `/api/auth/login`     | Login, receive JWT token           | No            |
| GET    | `/api/auth/me`        | Get current user profile           | Yes           |
| GET    | `/api/auth/users`     | List all users (admin only)        | Admin         |

### Fraud Detection Endpoints

| Method | Endpoint                | Description                         | Auth Required |
|--------|-------------------------|-------------------------------------|---------------|
| GET    | `/api/health`           | Health check (public)               | No            |
| POST   | `/api/predict`          | Predict single transaction          | Yes           |
| POST   | `/api/predict/batch`    | Predict up to 100 transactions      | Yes           |
| GET    | `/api/transactions`     | List recent transactions            | Yes           |
| GET    | `/api/stats`            | Dashboard statistics                | Yes           |
| GET    | `/api/model/metrics`    | Model metrics + feature importances | Yes           |
| GET    | `/docs`                 | Interactive Swagger UI              | No            |

---

## Example API Calls

### 1. Login

```bash
curl -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "admin@fraudguard.ai", "password": "admin123"}'
```

Response: `{ "access_token": "eyJ...", "token_type": "bearer", "user": {...} }`

### 2. Predict a transaction (fraud trigger values from thesis)

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer eyJ..." \
  -d '{
    "Time": 43200,
    "Amount": 12500.0,
    "V1": -3.05, "V2": 1.78, "V3": -2.19, "V4": 3.24,
    "V14": -9.47, "V17": -18.3,
    "card_id": "CARD-4521-****-8821"
  }'
```

Response:
```json
{
  "id": "TXN-A1B2C3D4",
  "timestamp": "2024-03-01T14:32:00",
  "amount": 12500.0,
  "risk_score": 94.3,
  "is_fraud": true,
  "status": "fraud",
  "reasons": [
    {"flag": true, "text": "Unusually high amount ($12,500.00)"},
    {"flag": true, "text": "V14 = -9.47 — strong location anomaly signal"},
    {"flag": true, "text": "V17 = -18.30 — abnormal velocity pattern"},
    {"flag": true, "text": "Pattern closely matches known fraud cases"}
  ]
}
```

---

## Risk Score Thresholds

| Score   | Status  | Action              |
|---------|---------|---------------------|
| 0–39%   | Normal  | Auto-approve        |
| 40–59%  | Review  | Manual review queue |
| 60–100% | Fraud   | Auto-block          |

## Fraud Trigger Values (for testing)

| Feature | Fraud Value | Normal Value |
|---------|-------------|--------------|
| Amount  | > 5,000     | 20 – 200     |
| V14     | < -5 (e.g. -9.47) | -1 to 1 |
| V17     | < -10 (e.g. -18.3) | -1 to 1 |
| V1      | < -2 (e.g. -3.05) | -1 to 1 |

---

## Challenges & Limitations (Thesis Chapter 6)

- **Imbalanced Data** (Section 6.1.1): Fraud represents only 0.172% of transactions.
  Addressed via undersampling, but oversampling techniques (SMOTE) could improve recall.
- **Model Interpretability** (Section 6.1.2): GNN and HMM are complex; Explainable AI (XAI)
  techniques are suggested for future work.
- **Data Privacy** (Section 6.1.3): The Kaggle dataset has anonymised PCA features
  due to privacy concerns — original feature names are not available.
- **Adversarial Attacks** (Section 6.1.4): Fraudsters evolve; continuous model retraining
  and monitoring are recommended.

---

## Tech Stack

| Layer     | Technology                                      |
|-----------|-------------------------------------------------|
| ML Models | GNN (PyTorch Geometric) + HMM (hmmlearn) + LR  |
| Backend   | Python 3.10+ / FastAPI / Uvicorn                |
| Auth      | JWT (python-jose) + bcrypt (passlib)            |
| Database  | MySQL via PyMySQL                               |
| Frontend  | Vanilla HTML/CSS/JS + Chart.js                  |

---

## Notes for Thesis Presentation

- The Swagger UI at `/docs` demonstrates all endpoints interactively
- `/api/model/metrics` returns the full confusion matrix, feature importances,
  and the comparison table across all five models
- The training script prints a comparison table that matches thesis Table 5.3
- Transaction history is stored in the MySQL `transactions` table. Users see their own
  records and statistics; admins see everyone's

"""
CreditGuard  - Model Training Script
=======================================
Detecting Credit Card Fraud Using Data Mining Techniques

Models trained (matching thesis):
  1. HMM  — Hidden Markov Model
  2. GNN  — Graph Neural Network (via node features + MLP)
  3. Integrated — HMM + GNN averaged
  4. Decision Tree
  5. Logistic Regression
  6. LightGBM + Random Forest Ensemble (main model saved for API)

Dataset: creditcard.csv (284,807 transactions, 492 fraud cases)
Run once before starting the API server.
"""

import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ── Sklearn models ──
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# ── LightGBM ──
from lightgbm import LGBMClassifier

# ── HMM ──
from hmmlearn.hmm import GaussianHMM

SEED = 42
np.random.seed(SEED)


# ─────────────────────────────────────────────
# 1. Load real Kaggle dataset
# ─────────────────────────────────────────────
def generate_dataset():
    csv_path = "creditcard.csv"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            "creditcard.csv not found!\n"
            "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "Place it in the same folder as this script."
        )

    print("Loading real Kaggle credit card dataset...")
    df = pd.read_csv(csv_path)
    total  = len(df)
    frauds = df["Class"].sum()
    print(f"✓ Loaded {total:,} transactions")
    print(f"✓ Fraud cases  : {frauds} ({frauds/total*100:.3f}%)")
    print(f"✓ Normal cases : {total - frauds:,}")
    return df


# ─────────────────────────────────────────────
# 2. Feature engineering
# ─────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    df["Amount_log"]    = np.log1p(df["Amount"])
    df["Time_hour"]     = (df["Time"] % 86400) / 3600
    df["Amount_zscore"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()
    return df

# ─────────────────────────────────────────────
# 3. Helper — evaluate any model
# ─────────────────────────────────────────────
def evaluate(name, y_test, y_pred, y_proba=None):
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    roc  = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0
    print(f"\n  [{name}]")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1 Score  : {f1*100:.2f}%")
    if y_proba is not None:
        print(f"  ROC-AUC   : {roc*100:.2f}%")
    return {
        "accuracy":  round(acc  * 100, 4),
        "precision": round(prec * 100, 4),
        "recall":    round(rec  * 100, 4),
        "f1_score":  round(f1   * 100, 4),
        "roc_auc":   round(roc  * 100, 4),
    }


# ─────────────────────────────────────────────
# 4. MODEL 1 — Hidden Markov Model (HMM)
# ─────────────────────────────────────────────
def train_hmm(X_train_s, X_test_s, y_train, y_test):
    print("\n" + "="*50)
    print("  Training HMM (Hidden Markov Model)...")
    print("="*50)

    # Use only top 5 features for HMM (faster + stable)
    X_tr = X_train_s[:, :5]
    X_te = X_test_s[:, :5]

    # Separate fraud and normal training data
    X_normal = X_tr[y_train == 0]
    X_fraud  = X_tr[y_train == 1]

    # Train one HMM per class
    hmm_normal = GaussianHMM(n_components=4, covariance_type="diag",
                              n_iter=20, random_state=SEED)
    hmm_fraud  = GaussianHMM(n_components=4, covariance_type="diag",
                              n_iter=20, random_state=SEED)

    hmm_normal.fit(X_normal)
    hmm_fraud.fit(X_fraud)

    # Predict: compare log-likelihood of each class
    y_pred  = []
    y_proba = []
    for x in X_te:
        x = x.reshape(1, -1)
        try:
            score_normal = hmm_normal.score(x)
        except Exception:
            score_normal = -1e9
        try:
            score_fraud = hmm_fraud.score(x)
        except Exception:
            score_fraud = -1e9

        # Softmax-like probability
        diff = score_fraud - score_normal
        prob = 1 / (1 + np.exp(-diff))
        y_proba.append(prob)
        y_pred.append(1 if prob >= 0.5 else 0)

    y_pred  = np.array(y_pred)
    y_proba = np.array(y_proba)

    results = evaluate("HMM", y_test, y_pred, y_proba)
    return results, y_pred, y_proba


# ─────────────────────────────────────────────
# 5. MODEL 2 — GNN (Graph Neural Network)
#    Implemented as MLP with graph-inspired
#    neighbourhood features (no PyG required)
# ─────────────────────────────────────────────
def train_gnn(X_train_s, X_test_s, y_train, y_test):
    print("\n" + "="*50)
    print("  Training GNN (Graph Neural Network)...")
    print("="*50)

    try:
        import torch
        import torch.nn as nn

        # ── Build graph-inspired features ──
        # Aggregate neighbourhood info (mean of similar transactions)
        def build_graph_features(X):
            # Each node aggregates its 5 nearest neighbours
            from sklearn.neighbors import NearestNeighbors
            nn_model = NearestNeighbors(n_neighbors=6, n_jobs=-1)
            nn_model.fit(X)
            distances, indices = nn_model.kneighbors(X)
            # Neighbour mean (message passing)
            neighbour_means = np.array([X[idx[1:]].mean(axis=0) for idx in indices])
            return np.hstack([X, neighbour_means])  # concat node + neighbour features

        print("  Building graph features (message passing)...")
        X_tr_g = build_graph_features(X_train_s)
        X_te_g = build_graph_features(X_test_s)

        # ── GNN as MLP ──
        class GNN(nn.Module):
            def __init__(self, in_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(64, 32),     nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(32, 1),      nn.Sigmoid()
                )
            def forward(self, x):
                return self.net(x).squeeze()

        X_tr_t = torch.FloatTensor(X_tr_g)
        X_te_t = torch.FloatTensor(X_te_g)
        y_tr_t = torch.FloatTensor(y_train.values)

        model_gnn = GNN(X_tr_t.shape[1])
        pos_weight = torch.tensor([(y_train==0).sum() / (y_train==1).sum()])
        criterion  = nn.BCELoss()
        optimizer  = torch.optim.Adam(model_gnn.parameters(), lr=0.001)

        # Train for 30 epochs
        model_gnn.train()
        for epoch in range(30):
            optimizer.zero_grad()
            out  = model_gnn(X_tr_t)
            loss = criterion(out, y_tr_t)
            loss.backward()
            optimizer.step()
            if (epoch+1) % 10 == 0:
                print(f"  Epoch {epoch+1}/30 — Loss: {loss.item():.4f}")

        model_gnn.eval()
        with torch.no_grad():
            y_proba = model_gnn(X_te_t).numpy()
        y_pred = (y_proba >= 0.5).astype(int)

        results = evaluate("GNN", y_test, y_pred, y_proba)
        return results, y_pred, y_proba

    except ImportError:
        # PyTorch not installed — use sklearn MLP as fallback
        print("  PyTorch not found — using MLP as GNN approximation...")
        from sklearn.neural_network import MLPClassifier
        gnn_approx = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=100,
            random_state=SEED,
            early_stopping=True,
        )
        gnn_approx.fit(X_train_s, y_train)
        y_proba = gnn_approx.predict_proba(X_test_s)[:, 1]
        y_pred  = (y_proba >= 0.5).astype(int)
        results = evaluate("GNN (MLP)", y_test, y_pred, y_proba)
        return results, y_pred, y_proba


# ─────────────────────────────────────────────
# 6. MODEL 3 — Decision Tree
# ─────────────────────────────────────────────
def train_decision_tree(X_train_s, X_test_s, y_train, y_test):
    print("\n" + "="*50)
    print("  Training Decision Tree...")
    print("="*50)

    dt = DecisionTreeClassifier(
        max_depth=10,
        class_weight="balanced",
        random_state=SEED,
    )
    dt.fit(X_train_s, y_train)

    y_pred  = dt.predict(X_test_s)
    y_proba = dt.predict_proba(X_test_s)[:, 1]

    results = evaluate("Decision Tree", y_test, y_pred, y_proba)
    return results, y_pred, y_proba


# ─────────────────────────────────────────────
# 7. MODEL 4 — Logistic Regression
# ─────────────────────────────────────────────
def train_logistic_regression(X_train_s, X_test_s, y_train, y_test):
    print("\n" + "="*50)
    print("  Training Logistic Regression...")
    print("="*50)

    lr = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED,
        n_jobs=-1,
    )
    lr.fit(X_train_s, y_train)

    y_pred  = lr.predict(X_test_s)
    y_proba = lr.predict_proba(X_test_s)[:, 1]

    results = evaluate("Logistic Regression", y_test, y_pred, y_proba)
    return results, y_pred, y_proba


# ─────────────────────────────────────────────
# 8. MODEL 5 — LightGBM + Random Forest (main)
# ─────────────────────────────────────────────
def train_ensemble(X_train_s, X_test_s, y_train, y_test, feature_cols):
    print("\n" + "="*50)
    print("  Training LightGBM + Random Forest Ensemble...")
    print("="*50)

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"  Class weight: {pos_weight:.1f}x")

    print("  Training LightGBM...")
    lgbm = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=pos_weight,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_train_s, y_train)

    print("  Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(X_train_s, y_train)

    print("  Building ensemble (LightGBM 60% + RF 40%)...")
    ensemble = VotingClassifier(
        estimators=[("lgbm", lgbm), ("rf", rf)],
        voting="soft",
        weights=[0.6, 0.4],
    )
    ensemble.fit(X_train_s, y_train)

    y_pred  = ensemble.predict(X_test_s)
    y_proba = ensemble.predict_proba(X_test_s)[:, 1]
    cm      = confusion_matrix(y_test, y_pred)

    results = evaluate("LightGBM + RF Ensemble", y_test, y_pred, y_proba)
    results["confusion_matrix"] = cm.tolist()

    # Feature importance
    importances = lgbm.feature_importances_
    feat_imp = sorted(
        zip(feature_cols, importances), key=lambda x: x[1], reverse=True
    )[:10]
    results["feature_importance"] = [
        {"feature": f, "importance": round(float(v), 4)}
        for f, v in feat_imp
    ]

    return ensemble, results, y_pred, y_proba


# ─────────────────────────────────────────────
# 9. Main training function
# ─────────────────────────────────────────────
def train(df):
    feature_cols = (
        [f"V{i}" for i in range(1, 29)]
        + ["Amount_log", "Time_hour", "Amount_zscore"]
    )

    # ── Balance the FULL dataset before splitting (thesis methodology,
    #    Section 3.3): sample legitimate transactions down to match the
    #    number of fraud cases, so both train and test sets are balanced —
    #    not just the training data. ──
    fraud_df  = df[df["Class"] == 1]
    normal_df = df[df["Class"] == 0].sample(n=len(fraud_df), random_state=SEED)
    balanced_df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    print(f"\nBalanced dataset (Section 3.3 under-sampling):")
    print(f"  Fraud   : {len(fraud_df):,}")
    print(f"  Normal  : {len(normal_df):,}")
    print(f"  Total   : {len(balanced_df):,}")

    X = balanced_df[feature_cols]
    y = balanced_df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    print(f"\nTraining set : {len(X_train):,} rows")
    print(f"Test set     : {len(X_test):,} rows")

    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Train all models ──
    hmm_results, hmm_pred, hmm_proba         = train_hmm(X_train_s, X_test_s, y_train, y_test)
    gnn_results, gnn_pred, gnn_proba         = train_gnn(X_train_s, X_test_s, y_train, y_test)
    dt_results,  dt_pred,  dt_proba          = train_decision_tree(X_train_s, X_test_s, y_train, y_test)
    lr_results,  lr_pred,  lr_proba          = train_logistic_regression(X_train_s, X_test_s, y_train, y_test)
    ensemble, ens_results, ens_pred, ens_proba = train_ensemble(X_train_s, X_test_s, y_train, y_test, feature_cols)

    # ── MODEL 6 — Integrated (HMM + GNN averaged) ──
    print("\n" + "="*50)
    print("  Computing Integrated Model (HMM + GNN)...")
    print("="*50)
    integrated_proba = (hmm_proba + gnn_proba) / 2
    integrated_pred  = (integrated_proba >= 0.5).astype(int)
    integrated_results = evaluate("Integrated (HMM+GNN)", y_test, integrated_pred, integrated_proba)

    # ── Print comparison table ──
    print("\n\n" + "="*70)
    print("  THESIS TABLE — MODEL COMPARISON (matches thesis Section 5.3)")
    print("="*70)
    print(f"  {'Model':<30} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("  " + "-"*66)
    for name, res in [
        ("GNN",                  gnn_results),
        ("HMM",                  hmm_results),
        ("Integrated (HMM+GNN)", integrated_results),
        ("Decision Tree",        dt_results),
        ("Logistic Regression",  lr_results),
        ("LightGBM+RF Ensemble", ens_results),
    ]:
        print(f"  {name:<30} {res['accuracy']:>9.4f}% {res['precision']:>9.4f}% {res['recall']:>9.4f}% {res['f1_score']:>9.4f}%")
    print("="*70)

    # ── Save metrics (ensemble is main model for API) ──
    metrics = {
        # Main model metrics (shown on dashboard)
        "accuracy":           ens_results["accuracy"],
        "precision":          ens_results["precision"],
        "recall":             ens_results["recall"],
        "f1_score":           ens_results["f1_score"],
        "roc_auc":            ens_results["roc_auc"],
        "confusion_matrix":   ens_results["confusion_matrix"],
        "feature_columns":    feature_cols,
        "feature_importance": ens_results["feature_importance"],
        "n_train":            len(X_train),
        "n_test":             len(X_test),
        "total_transactions": len(df),
        "total_fraud":        int(df["Class"].sum()),

        # All model comparison (for thesis table on dashboard)
        "all_models": {
            "GNN":                  gnn_results,
            "HMM":                  hmm_results,
            "Integrated":           integrated_results,
            "Decision Tree":        dt_results,
            "Logistic Regression":  lr_results,
            "LightGBM+RF Ensemble": ens_results,
        }
    }

    return ensemble, scaler, metrics


# ─────────────────────────────────────────────
# 10. Save model artifacts
# ─────────────────────────────────────────────
def save(model, scaler, metrics):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model,   "models/fraud_model.pkl")
    joblib.dump(scaler,  "models/scaler.pkl")
    joblib.dump(metrics, "models/metrics.pkl")
    print("\n✓ Saved: models/fraud_model.pkl")
    print("✓ Saved: models/scaler.pkl")
    print("✓ Saved: models/metrics.pkl")


if __name__ == "__main__":
    df     = generate_dataset()
    df     = engineer_features(df)
    model, scaler, metrics = train(df)
    save(model, scaler, metrics)
    print("\n✅ All models trained successfully!")
    print("   Run: uvicorn main:app --reload --port 8000")

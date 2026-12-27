"""
CreditGuard  - FastAPI Backend (with Authentication)
======================================================
New Auth Endpoints:
  POST /api/auth/signup   – Register a new user
  POST /api/auth/login    – Login, get JWT token
  GET  /api/auth/me       – Get current user profile
  GET  /api/auth/users    – List all users (admin only)

Existing Endpoints (now JWT-protected):
  POST /api/predict          – Predict fraud for a single transaction
  POST /api/predict/batch    – Predict fraud for multiple transactions
  GET  /api/transactions     – List recent transactions
  GET  /api/stats            – Dashboard statistics
  GET  /api/model/metrics    – Model performance metrics
  GET  /api/health           – Health check (public)

Run:
  python train_model.py      # first time only
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""


import os, uuid, math, random, hashlib, json
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import joblib
import pymysql
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

load_dotenv()  # before the imports below read the environment

from auth import get_current_user, TokenData
from auth_routes import router as auth_router
from database import init_db, ping, DatabaseNotConfigured

# ─────────────────────────────────────────────
# Load model artifacts
# ─────────────────────────────────────────────
MODEL_PATH   = "models/fraud_model.pkl"
SCALER_PATH  = "models/scaler.pkl"
METRICS_PATH = "models/metrics.pkl"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        "Model not found. Run `python train_model.py` first."
    )

model   = joblib.load(MODEL_PATH)
scaler  = joblib.load(SCALER_PATH)
metrics = joblib.load(METRICS_PATH)

FEATURE_COLS: list[str] = metrics["feature_columns"]

# ─────────────────────────────────────────────
# In-memory transaction log (last 500)
# ─────────────────────────────────────────────
MAX_LOG = 500
transaction_log: list[dict] = []


def _seed_log():
    """Populate with 30 realistic seed transactions on startup."""
    base_time = datetime.now() - timedelta(hours=8)
    for i in range(30):
        is_fraud = random.random() < 0.12
        amount = (
            round(random.uniform(200, 15000), 2)
            if is_fraud
            else round(random.uniform(5, 800), 2)
        )
        score = (
            round(random.uniform(72, 99), 1)
            if is_fraud
            else round(random.uniform(1, 25), 1)
        )
        transaction_log.append({
            "id": f"TXN-{50000 - i:05d}",
            "timestamp": (base_time + timedelta(minutes=i * 17)).isoformat(),
            "amount": amount,
            "risk_score": score,
            "is_fraud": is_fraud,
            "status": "fraud" if is_fraud else ("review" if score > 50 else "normal"),
            "card": f"CARD-{random.randint(1000,9999)}-****-{random.randint(1000,9999)}",
            "reasons": _explain(score, amount, is_fraud),
        })


def _explain(score: float, amount: float, is_fraud: bool) -> list[dict]:
    reasons = []
    if amount > 5000:
        reasons.append({"flag": True,  "text": "Unusually high transaction amount"})
    else:
        reasons.append({"flag": False, "text": "Amount within normal range"})
    if is_fraud:
        reasons.append({"flag": True,  "text": "V14 feature far from baseline (location anomaly)"})
        reasons.append({"flag": True,  "text": "V17 indicates abnormal velocity pattern"})
    else:
        reasons.append({"flag": False, "text": "Transaction pattern matches user history"})
    if score > 80:
        reasons.append({"flag": True,  "text": "Pattern matches known fraud cases"})
    return reasons


_seed_log()

# ─────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────
app = FastAPI(
    title="CreditGuard AI",
    description="Real-time credit card fraud detection API",
    version="2.4.0",
)

# Browsers on another domain (the Vercel frontend) must be listed in
# ALLOWED_ORIGINS, comma separated. Unset means local development.
ALLOWED_ORIGINS = [
    o.strip().rstrip("/")
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=None if ALLOWED_ORIGINS else r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(DatabaseNotConfigured)
@app.exception_handler(pymysql.err.OperationalError)
async def database_unavailable(request, exc):
    print(f"⚠️  Database error: {exc}")
    return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

# ── Include auth router ──
app.include_router(auth_router)

# ── Initialize database on startup ──
@app.on_event("startup")
async def startup_event():
    try:
        init_db()
        print("✅ Auth database ready")
    except Exception as e:
        print(f"⚠️  Database init failed: {e}")
        print("   Check the MYSQL* environment variables")

# Serve frontend from static/
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────
class TransactionInput(BaseModel):
    Time:   float = Field(..., example=43200)
    Amount: float = Field(..., example=5000.0)
    V1:  float = Field(0.0); V2:  float = Field(0.0); V3:  float = Field(0.0)
    V4:  float = Field(0.0); V5:  float = Field(0.0); V6:  float = Field(0.0)
    V7:  float = Field(0.0); V8:  float = Field(0.0); V9:  float = Field(0.0)
    V10: float = Field(0.0); V11: float = Field(0.0); V12: float = Field(0.0)
    V13: float = Field(0.0); V14: float = Field(0.0, example=-9.47)
    V15: float = Field(0.0); V16: float = Field(0.0)
    V17: float = Field(0.0, example=-18.3)
    V18: float = Field(0.0); V19: float = Field(0.0); V20: float = Field(0.0)
    V21: float = Field(0.0); V22: float = Field(0.0); V23: float = Field(0.0)
    V24: float = Field(0.0); V25: float = Field(0.0); V26: float = Field(0.0)
    V27: float = Field(0.0); V28: float = Field(0.0)
    card_id: Optional[str] = Field(None)


class BatchInput(BaseModel):
    transactions: list[TransactionInput]


class CardCheckInput(BaseModel):
    card_number: str = Field(..., example="4532015112830366", description="13-19 digit card number")
    amount: float = Field(..., example=250.0, description="Transaction amount in USD")

    @field_validator("card_number")
    @classmethod
    def card_number_valid(cls, v):
        digits = "".join(ch for ch in v if ch.isdigit())
        if len(digits) < 13 or len(digits) > 19:
            raise ValueError(
                f"Card number must be 13-19 digits (ISO/IEC 7812 standard) — got {len(digits)}"
            )
        return digits


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _build_feature_vector(tx: TransactionInput) -> np.ndarray:
    raw = {f"V{i}": getattr(tx, f"V{i}") for i in range(1, 29)}
    raw["Amount"] = tx.Amount
    raw["Time"]   = tx.Time
    amount_log    = math.log1p(tx.Amount)
    time_hour     = (tx.Time % 86400) / 3600
    amount_zscore = (tx.Amount - 88.35) / 250.12
    row = [raw[f"V{i}"] for i in range(1, 29)] + [amount_log, time_hour, amount_zscore]
    return np.array(row).reshape(1, -1)


def _generate_reasons(tx: TransactionInput, score: float) -> list[dict]:
    reasons = []
    if tx.Amount > 5000:
        reasons.append({"flag": True,  "text": f"Unusually high amount (${tx.Amount:,.2f})"})
    else:
        reasons.append({"flag": False, "text": f"Amount within normal range (${tx.Amount:,.2f})"})
    if abs(tx.V14) > 5:
        reasons.append({"flag": True,  "text": f"V14 = {tx.V14:.2f} — strong location anomaly signal"})
    else:
        reasons.append({"flag": False, "text": f"V14 = {tx.V14:.2f} — within normal bounds"})
    if abs(tx.V17) > 10:
        reasons.append({"flag": True,  "text": f"V17 = {tx.V17:.2f} — abnormal velocity pattern"})
    if tx.V1 < -2:
        reasons.append({"flag": True,  "text": f"V1 = {tx.V1:.2f} — atypical PCA component"})
    if tx.V4 > 3:
        reasons.append({"flag": True,  "text": f"V4 = {tx.V4:.2f} — elevated merchant risk score"})
    if abs(tx.V12) > 4:
        reasons.append({"flag": True,  "text": f"V12 = {tx.V12:.2f} — deviation from spending profile"})
    if score > 80:
        reasons.append({"flag": True,  "text": "Pattern closely matches known fraud cases in training data"})
    elif score < 20:
        reasons.append({"flag": False, "text": "Transaction pattern consistent with user history"})
    hour = (tx.Time % 86400) / 3600
    if hour < 4 or hour > 23:
        reasons.append({"flag": True,  "text": f"Transaction at unusual hour ({hour:.1f}h)"})
    return reasons[:6]


def _derive_transaction_from_card(card_number: str, amount: float) -> TransactionInput:
    """
    Real credit card numbers never appear inside the Kaggle training data —
    only anonymised PCA components (V1-V28) do, for privacy reasons.
    To let a user test ANY card number + amount, we deterministically derive
    a plausible V1-V28 feature pattern from a hash of the card number, so the
    SAME card number always produces the SAME result (consistent, like a real
    system would be), while amount still meaningfully influences the risk score.
    """
    clean = "".join(ch for ch in card_number if ch.isalnum()) or "0000000000000000"
    seed = int(hashlib.sha256(clean.encode()).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(seed)

    base = rng.normal(0, 1, size=28)          # deterministic "fingerprint" per card
    scaled = base * 2.2                        # spread into a realistic V-range

    # Larger amounts nudge the two most fraud-indicative features
    # (V14 = location anomaly, V17 = velocity pattern) further from baseline —
    # mirroring the real-world pattern the trained model already learned.
    amt_factor = min(amount / 3000.0, 3.0)
    scaled[13] -= amt_factor * 2.1   # V14 (index 13)
    scaled[16] -= amt_factor * 3.0   # V17 (index 16)
    scaled[0]  -= amt_factor * 0.4   # V1
    scaled[3]  += amt_factor * 0.6   # V4

    time_seconds = float((seed % 86400))
    masked = clean[:4] + "-****-" + clean[-4:] if len(clean) >= 8 else "CARD-****-****"

    field_names = [f"V{i}" for i in range(1, 29)]
    values = {name: float(scaled[i]) for i, name in enumerate(field_names)}

    return TransactionInput(
        Time=time_seconds,
        Amount=amount,
        card_id=masked,
        **values,
    )


def _predict_one(tx: TransactionInput) -> dict:
    vec = _build_feature_vector(tx)
    vec_scaled = scaler.transform(vec)
    proba    = model.predict_proba(vec_scaled)[0][1]
    is_fraud = bool(proba >= 0.5)
    score    = round(proba * 100, 1)
    status   = "fraud" if is_fraud else ("review" if score >= 40 else "normal")
    reasons  = _generate_reasons(tx, score)
    tx_record = {
        "id":        f"TXN-{uuid.uuid4().hex[:8].upper()}",
        "timestamp": datetime.now().isoformat(),
        "amount":    round(tx.Amount, 2),
        "risk_score": score,
        "is_fraud":   is_fraud,
        "status":     status,
        "card":       tx.card_id or "CARD-****-****-****",
        "reasons":    reasons,
        "model_version": "2.4.0",
    }
    transaction_log.insert(0, tx_record)
    if len(transaction_log) > MAX_LOG:
        transaction_log.pop()
    return tx_record


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {"service": "CreditGuard AI", "version": "2.4.0", "docs": "/docs"}


@app.get("/config.js", include_in_schema=False)
async def frontend_config():
    """Tell the page served by this backend where the API is."""
    url = os.getenv("API_BASE_URL")
    if not url and os.getenv("RAILWAY_PUBLIC_DOMAIN"):
        url = "https://" + os.environ["RAILWAY_PUBLIC_DOMAIN"]
    if not url:
        return FileResponse("static/config.js", media_type="application/javascript")
    body = f"window.APP_CONFIG = {json.dumps({'API_URL': url})};\n"
    return Response(body, media_type="application/javascript")


@app.get("/api/health")
def health():
    """Public health check — no auth required."""
    return {
        "status": "ok",
        "model_loaded": True,
        "database": "ok" if ping() else "unavailable",
        "transactions_logged": len(transaction_log),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/predict")
async def predict(
    tx: TransactionInput,
    current_user: TokenData = Depends(get_current_user),   # 🔒 JWT required
):
    return _predict_one(tx)


@app.post("/api/predict/card")
async def predict_by_card(
    data: CardCheckInput,
    current_user: TokenData = Depends(get_current_user),   # 🔒 JWT required
):
    """
    Simple demo-friendly endpoint: check a card number + amount only.
    Internally derives a deterministic feature pattern from the card number
    (see _derive_transaction_from_card) and runs it through the same trained
    model used everywhere else in the system.
    """
    tx = _derive_transaction_from_card(data.card_number, data.amount)
    return _predict_one(tx)


@app.post("/api/predict/batch")
async def predict_batch(
    batch: BatchInput,
    current_user: TokenData = Depends(get_current_user),   # 🔒 JWT required
):
    if len(batch.transactions) > 100:
        raise HTTPException(status_code=400, detail="Max 100 transactions per batch.")
    results = [_predict_one(tx) for tx in batch.transactions]
    fraud_count = sum(1 for r in results if r["is_fraud"])
    return {
        "total": len(results),
        "fraud_detected": fraud_count,
        "fraud_rate": round(fraud_count / len(results) * 100, 2),
        "results": results,
    }


@app.get("/api/transactions")
async def get_transactions(
    status: Optional[str] = Query(None),
    limit:  int           = Query(50, ge=1, le=500),
    offset: int           = Query(0, ge=0),
    search: Optional[str] = Query(None),
    current_user: TokenData = Depends(get_current_user),   # 🔒 JWT required
):
    rows = transaction_log
    if status and status in ("fraud", "normal", "review"):
        rows = [r for r in rows if r["status"] == status]
    if search:
        q = search.lower()
        rows = [r for r in rows if q in r["id"].lower() or q in r["card"].lower()]
    total = len(rows)
    page  = rows[offset: offset + limit]
    return {"total": total, "offset": offset, "limit": limit, "transactions": page}


@app.get("/api/stats")
async def get_stats(
    current_user: TokenData = Depends(get_current_user),   # 🔒 JWT required
):
    total   = len(transaction_log)
    frauds  = [t for t in transaction_log if t["is_fraud"]]
    reviews = [t for t in transaction_log if t["status"] == "review"]
    fraud_count  = len(frauds)
    fraud_rate   = round(fraud_count / total * 100, 2) if total else 0
    amount_saved = round(sum(t["amount"] for t in frauds), 2)
    hourly = {}
    for t in transaction_log:
        try:
            hour = datetime.fromisoformat(t["timestamp"]).hour
        except Exception:
            hour = 0
        hourly.setdefault(hour, {"normal": 0, "fraud": 0})
        if t["is_fraud"]:
            hourly[hour]["fraud"] += 1
        else:
            hourly[hour]["normal"] += 1
    hourly_list = [{"hour": h, **hourly.get(h, {"normal": 0, "fraud": 0})} for h in range(24)]
    top_alerts  = sorted(
        [t for t in transaction_log if t["risk_score"] >= 70],
        key=lambda x: x["risk_score"], reverse=True
    )[:5]
    return {
        "total_transactions": total,
        "fraud_detected":     fraud_count,
        "fraud_rate":         fraud_rate,
        "under_review":       len(reviews),
        "amount_blocked":     amount_saved,
        "hourly_breakdown":   hourly_list,
        "top_alerts":         top_alerts,
        "model_metrics": {
            "accuracy":  metrics["accuracy"],
            "precision": metrics["precision"],
            "recall":    metrics["recall"],
            "f1_score":  metrics["f1_score"],
        },
    }


@app.get("/api/model/metrics")
async def get_model_metrics(
    current_user: TokenData = Depends(get_current_user),   # 🔒 JWT required
):
    return {
        "accuracy":           metrics["accuracy"],
        "precision":          metrics["precision"],
        "recall":             metrics["recall"],
        "f1_score":           metrics["f1_score"],
        "roc_auc":            metrics["roc_auc"],
        "confusion_matrix":   metrics["confusion_matrix"],
        "feature_importance": metrics["feature_importance"],
        "n_train":            metrics["n_train"],
        "n_test":             metrics["n_test"],
        "total_transactions": metrics.get("total_transactions", 0),
        "total_fraud":        metrics.get("total_fraud", 0),
        "model_type": "LightGBM + RandomForest Ensemble",
        "all_models":         metrics.get("all_models", {}),
        "version":            "2.4.0",
    }
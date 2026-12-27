"""
auth.py — FraudGuard  Authentication
=======================================
Handles:
  - Password hashing (bcrypt)
  - JWT token creation & verification
  - Current user dependency for protected routes
"""

import os
from datetime import datetime, timedelta
from typing import Optional

from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

# ── Secret key that signs login tokens ──
# Must come from the environment. There is no fallback: a generated key would
# change on every restart, and a key in the code would let anyone forge tokens.
PUBLISHED_KEYS = {"fraudguard-secret-key-change-in-production-2024"}  # once in this repo
MIN_KEY_LENGTH = 32


class SecretKeyNotConfigured(RuntimeError):
    pass


def secret_key() -> str:
    key = os.getenv("SECRET_KEY", "")
    if len(key) < MIN_KEY_LENGTH or key in PUBLISHED_KEYS:
        raise SecretKeyNotConfigured(
            f"Set SECRET_KEY to a random value of at least {MIN_KEY_LENGTH} characters")
    return key


ALGORITHM  = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 8  # 8 hours

# ── Password hashing ──
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


# ── Schemas ──
class TokenData(BaseModel):
    id: Optional[int] = None
    username: Optional[str] = None
    role: Optional[str] = None


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

# creates acces token function

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, secret_key(), algorithm=ALGORITHM)


def decode_token(token: str) -> int:
    """Return the user id from a token that is signed by us and not expired."""
    try:
        payload = jwt.decode(token, secret_key(), algorithms=[ALGORITHM],
                             options={"require_exp": True, "require_sub": True})
        return int(payload["sub"])
    except (JWTError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def get_current_user(token: str = Depends(oauth2_scheme)) -> TokenData:
    """
    The account is read from the database on every request, so deleting,
    deactivating or demoting a user takes effect at once.
    """
    from database import get_user_by_id  # imported here: database imports this module

    user = get_user_by_id(decode_token(token))
    if not user or not user["is_active"]:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return TokenData(id=user["id"], username=user["username"], role=user["role"])


async def require_admin(current_user: TokenData = Depends(get_current_user)) -> TokenData:
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return current_user

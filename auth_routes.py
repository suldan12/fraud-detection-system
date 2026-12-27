"""
auth_routes.py — FraudGuard AI Auth Routes
===========================================
Endpoints:
  POST /api/auth/signup   — Register new user
  POST /api/auth/login    — Login and get JWT token
  GET  /api/auth/me       — Get current user profile
  GET  /api/auth/users    — List all users (admin only)
"""

from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, EmailStr, field_validator
from auth import (
    verify_password, create_access_token,
    get_current_user, require_admin, TokenData
)
from database import (
    get_user_by_email, get_user_by_username,
    create_user, update_last_login,
    get_all_users, email_exists, username_exists,
    get_user_by_id, count_active_admins,
    set_user_status, set_user_role, delete_user,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


# ── Schemas ──────────────────────────────────────────────

class SignupRequest(BaseModel):
    username:  str
    email:     str
    password:  str
    full_name: str

    @field_validator("username")
    @classmethod
    def username_valid(cls, v):
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Username must be at least 3 characters")
        if len(v) > 30:
            raise ValueError("Username must be under 30 characters")
        if not v.replace("_","").replace("-","").isalnum():
            raise ValueError("Username can only contain letters, numbers, _ and -")
        return v.lower()

    @field_validator("password")
    @classmethod
    def password_valid(cls, v):
        if len(v) < 6:
            raise ValueError("Password must be at least 6 characters")
        return v

    @field_validator("full_name")
    @classmethod
    def fullname_valid(cls, v):
        v = v.strip()
        if len(v) < 2:
            raise ValueError("Full name is required")
        return v


class LoginRequest(BaseModel):
    email:    str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user: dict


class StatusUpdateRequest(BaseModel):
    is_active: bool


class RoleUpdateRequest(BaseModel):
    role: str

    @field_validator("role")
    @classmethod
    def role_valid(cls, v):
        v = v.strip().lower()
        if v not in ("admin", "user"):
            raise ValueError("Role must be 'admin' or 'user'")
        return v


def _serialize_user(u: dict) -> dict:
    """Shared helper to format a user row for API responses."""
    created  = u["created_at"]
    last_log = u["last_login"]
    if isinstance(created, datetime):  created  = created.isoformat()
    if isinstance(last_log, datetime): last_log = last_log.isoformat()
    return {
        "id":         u["id"],
        "username":   u["username"],
        "email":      u["email"],
        "role":       u["role"],
        "full_name":  u["full_name"],
        "is_active":  bool(u["is_active"]),
        "created_at": created,
        "last_login": last_log,
    }


# ── Routes ───────────────────────────────────────────────

@router.post("/signup", status_code=201)
async def signup(data: SignupRequest):
    """Register a new user account."""
    if email_exists(data.email.lower().strip()):
        raise HTTPException(status_code=400, detail="Email already registered")
    if username_exists(data.username):
        raise HTTPException(status_code=400, detail="Username already taken")

    user = create_user(
        username=data.username,
        email=data.email.lower().strip(),
        password=data.password,
        full_name=data.full_name,
        role="user",
    )

    return {
        "message": "Account created successfully",
        "user": {
            "id":        user["id"],
            "username":  user["username"],
            "email":     user["email"],
            "role":      user["role"],
            "full_name": user["full_name"],
        }
    }


@router.post("/login", response_model=LoginResponse)
async def login(data: LoginRequest):
    """Login with email and password. Returns JWT access token."""
    user = get_user_by_email(data.email.lower().strip())
    if not user or not verify_password(data.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if not user["is_active"]:
        raise HTTPException(status_code=403, detail="Account is disabled")

    update_last_login(user["id"])

    token = create_access_token({"sub": user["username"], "role": user["role"]})

    # Convert datetime objects for JSON serialization
    created = user["created_at"]
    if isinstance(created, datetime):
        created = created.isoformat()

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id":         user["id"],
            "username":   user["username"],
            "email":      user["email"],
            "role":       user["role"],
            "full_name":  user["full_name"],
            "created_at": created,
        }
    }


@router.get("/me")
async def get_me(current_user: TokenData = Depends(get_current_user)):
    """Get the currently logged-in user's profile."""
    user = get_user_by_username(current_user.username)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    created  = user["created_at"]
    last_log = user["last_login"]
    if isinstance(created, datetime):  created  = created.isoformat()
    if isinstance(last_log, datetime): last_log = last_log.isoformat()

    return {
        "id":         user["id"],
        "username":   user["username"],
        "email":      user["email"],
        "role":       user["role"],
        "full_name":  user["full_name"],
        "created_at": created,
        "last_login": last_log,
    }


@router.get("/users")
async def list_users(admin: TokenData = Depends(require_admin)):
    """List all users — admin only."""
    users = get_all_users()
    result = [_serialize_user(u) for u in users]
    return {"users": result, "total": len(result)}


@router.get("/users/{user_id}")
async def get_user_detail(user_id: int, admin: TokenData = Depends(require_admin)):
    """Get a single user's full profile — admin only."""
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return _serialize_user(user)


@router.patch("/users/{user_id}/status")
async def update_user_status(
    user_id: int,
    data: StatusUpdateRequest,
    admin: TokenData = Depends(require_admin),
):
    """Activate or deactivate a user account — admin only."""
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Prevent an admin from locking themselves out
    if user["username"] == admin.username and not data.is_active:
        raise HTTPException(status_code=400, detail="You cannot deactivate your own account")

    # Prevent deactivating the last remaining active admin
    if user["role"] == "admin" and not data.is_active:
        if count_active_admins(exclude_id=user_id) == 0:
            raise HTTPException(status_code=400, detail="Cannot deactivate the last active admin")

    updated = set_user_status(user_id, data.is_active)
    return {
        "message": f"User {'activated' if data.is_active else 'deactivated'} successfully",
        "user": _serialize_user(updated),
    }


@router.patch("/users/{user_id}/role")
async def update_user_role(
    user_id: int,
    data: RoleUpdateRequest,
    admin: TokenData = Depends(require_admin),
):
    """Promote/demote a user between 'admin' and 'user' (analyst) — admin only."""
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Prevent an admin from demoting themselves
    if user["username"] == admin.username and data.role != "admin":
        raise HTTPException(status_code=400, detail="You cannot change your own role")

    # Prevent demoting the last remaining active admin
    if user["role"] == "admin" and data.role != "admin" and user["is_active"]:
        if count_active_admins(exclude_id=user_id) == 0:
            raise HTTPException(status_code=400, detail="Cannot demote the last active admin")

    updated = set_user_role(user_id, data.role)
    return {
        "message": f"User role updated to '{data.role}'",
        "user": _serialize_user(updated),
    }


@router.delete("/users/{user_id}")
async def remove_user(user_id: int, admin: TokenData = Depends(require_admin)):
    """Permanently delete a user account — admin only."""
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Prevent an admin from deleting themselves
    if user["username"] == admin.username:
        raise HTTPException(status_code=400, detail="You cannot delete your own account")

    # Prevent deleting the last remaining active admin
    if user["role"] == "admin" and user["is_active"]:
        if count_active_admins(exclude_id=user_id) == 0:
            raise HTTPException(status_code=400, detail="Cannot delete the last active admin")

    deleted = delete_user(user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="User not found")
    return {"message": "User deleted successfully"}

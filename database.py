from __future__ import annotations

"""
database.py — FraudGuard  MySQL Database
===========================================
Handles:
  - MySQL connection via PyMySQL
  - Users table creation
  - CRUD operations for users
"""
import os
from dotenv import load_dotenv
import pymysql
import pymysql.cursors
from auth import hash_password


# Load .env file
load_dotenv()

# ── MySQL Config — change these to match your MySQL setup ──
DB_CONFIG = {
    "host": os.getenv("DB_HOST") or os.getenv("HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "charset": "utf8mb4",
    "cursorclass": pymysql.cursors.DictCursor,
}


def get_connection():
    """Get a new MySQL connection."""
    return pymysql.connect(**DB_CONFIG)


def init_db():
    """
    Create the database and users table if they don't exist.
    Also creates a default admin account.
    Run this once on startup.
    """
    # First connect without database to create it if needed
    cfg = DB_CONFIG.copy()
    db_name = cfg.pop("database")
    cfg.pop("cursorclass")

    conn = pymysql.connect(**cfg, cursorclass=pymysql.cursors.DictCursor)
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        conn.commit()
    finally:
        conn.close()

    # Now connect to the database and create the table
    #  hello = hash_password("123455678")
    conn = get_connection()
    try:

        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id            INT AUTO_INCREMENT PRIMARY KEY,
                    username      VARCHAR(80)  NOT NULL UNIQUE,
                    email         VARCHAR(150) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    role          ENUM('admin','user') NOT NULL DEFAULT 'user',
                    full_name     VARCHAR(120),
                    is_active     TINYINT(1) NOT NULL DEFAULT 1,
                    created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    last_login    DATETIME
                )
            """)
            # Create default admin if no admin exists
            cur.execute("SELECT id FROM users WHERE role = 'admin' LIMIT 1")
            if not cur.fetchone():
                cur.execute("""
                    INSERT INTO users (username, email, password_hash, role, full_name)
                    VALUES (%s, %s, %s, %s, %s)
                """, (
                    "admin",
                    "admin@fraudguard.ai",
                   hash_password(os.getenv("ADMIN_PASSWORD", "admin123")),
                    "admin",
                    "System Administrator",
                ))
                print("✅ Default admin created: admin@fraudguard.ai")
        conn.commit()
        print("✅ Database initialized successfully")
    finally:
        conn.close()


# ── User CRUD ──────────────────────────────────────────────

def get_user_by_email(email: str) -> dict | None:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE email = %s AND is_active = 1", (email,))
            return cur.fetchone()
    finally:
        conn.close()


def get_user_by_username(username: str) -> dict | None:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE username = %s AND is_active = 1", (username,))
            return cur.fetchone()
    finally:
        conn.close()


def create_user(username: str, email: str, password: str, full_name: str, role: str = "user") -> dict:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO users (username, email, password_hash, role, full_name)
                VALUES (%s, %s, %s, %s, %s)
            """, (username, email, hash_password(password), role, full_name))
            conn.commit()
            cur.execute("SELECT * FROM users WHERE id = LAST_INSERT_ID()")
            return cur.fetchone()
    finally:
        conn.close()


def update_last_login(user_id: int):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE users SET last_login = NOW() WHERE id = %s", (user_id,))
        conn.commit()
    finally:
        conn.close()


def get_all_users() -> list:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, username, email, role, full_name, is_active, created_at, last_login FROM users ORDER BY created_at DESC")
            return cur.fetchall()
    finally:
        conn.close()


def email_exists(email: str) -> bool:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE email = %s", (email,))
            return cur.fetchone() is not None
    finally:
        conn.close()


def username_exists(username: str) -> bool:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE username = %s", (username,))
            return cur.fetchone() is not None
    finally:
        conn.close()


# ── Admin user management ───────────────────────────────────

def get_user_by_id(user_id: int) -> dict | None:
    """Fetch a single user by id (regardless of active status), for admin views."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE id = %s", (user_id,))
            return cur.fetchone()
    finally:
        conn.close()


def count_active_admins(exclude_id: int | None = None) -> int:
    """Count active admin accounts, optionally excluding one user (used for
    'last admin' safety checks before demoting/deactivating/deleting)."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if exclude_id is not None:
                cur.execute(
                    "SELECT COUNT(*) AS c FROM users "
                    "WHERE role = 'admin' AND is_active = 1 AND id != %s",
                    (exclude_id,),
                )
            else:
                cur.execute(
                    "SELECT COUNT(*) AS c FROM users WHERE role = 'admin' AND is_active = 1"
                )
            row = cur.fetchone()
            return row["c"] if row else 0
    finally:
        conn.close()


def set_user_status(user_id: int, is_active: bool) -> dict | None:
    """Activate or deactivate a user account."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE users SET is_active = %s WHERE id = %s",
                (1 if is_active else 0, user_id),
            )
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE id = %s", (user_id,))
            return cur.fetchone()
    finally:
        conn.close()


def set_user_role(user_id: int, role: str) -> dict | None:
    """Change a user's role. role must be 'admin' or 'user' (analyst)."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE users SET role = %s WHERE id = %s",
                (role, user_id),
            )
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE id = %s", (user_id,))
            return cur.fetchone()
    finally:
        conn.close()


def delete_user(user_id: int) -> bool:
    """Permanently remove a user account. Returns True if a row was deleted."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE id = %s", (user_id,))
            deleted = cur.rowcount > 0
        conn.commit()
        return deleted
    finally:
        conn.close()
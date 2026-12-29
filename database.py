
from __future__ import annotations

"""
database.py — FraudGuard MySQL Database
========================================
Handles:
  - MySQL connection via PyMySQL
  - Database and table initialization
  - Default admin account creation
  - User CRUD operations
  - Transaction history and statistics
"""

import json
import os
from datetime import timezone

from dotenv import load_dotenv
import pymysql
import pymysql.cursors

from auth import hash_password, TokenData


# Load environment variables
load_dotenv()


# ── MySQL configuration ────────────────────────────────────

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class DatabaseNotConfigured(RuntimeError):
    pass


def db_config() -> dict:
    values = {
        "host": os.getenv("MYSQLHOST") or os.getenv("DB_HOST") or os.getenv("HOST"),
        "user": os.getenv("MYSQLUSER") or os.getenv("DB_USER"),
        "password": os.getenv("MYSQLPASSWORD") or os.getenv("DB_PASSWORD"),
        "database": os.getenv("MYSQLDATABASE") or os.getenv("DB_NAME"),
    }

    names = {
        "host": "MYSQLHOST",
        "user": "MYSQLUSER",
        "password": "MYSQLPASSWORD",
        "database": "MYSQLDATABASE",
    }

    missing = [names[k] for k, v in values.items() if not v]

    if missing:
        raise DatabaseNotConfigured(
            "Database not configured, set: " + ", ".join(missing)
        )

    return {
        **values,
        "port": int(
            os.getenv("MYSQLPORT") or os.getenv("DB_PORT") or "3306"
        ),
        "charset": "utf8mb4",
        "cursorclass": pymysql.cursors.DictCursor,
        "connect_timeout": 5,
    }


_schema_ready = False


def _connect():
    return pymysql.connect(**db_config())


def get_connection():
    """Get a connection, initializing the database if necessary."""

    if not _schema_ready:
        init_db()

    return _connect()


def ping() -> bool:
    """Check whether the database connection works."""

    try:
        conn = _connect()
        conn.close()
        return True

    except (DatabaseNotConfigured, pymysql.MySQLError):
        return False


# ── Database initialization ────────────────────────────────

def init_db():
    """
    Create the database and required tables if they do not exist.

    Also creates a default admin account if no admin exists.
    Existing users and transactions are preserved.
    """

    global _schema_ready

    # Connect without selecting a database first
    cfg = db_config()

    db_name = cfg.pop("database")
    cfg.pop("cursorclass")

    conn = pymysql.connect(
        **cfg,
        cursorclass=pymysql.cursors.DictCursor
    )

    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 "
                "COLLATE utf8mb4_unicode_ci"
            )

        conn.commit()

    finally:
        conn.close()

    # Connect to the selected database
    conn = _connect()

    try:
        with conn.cursor() as cur:

            # Users table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(80) NOT NULL UNIQUE,
                    email VARCHAR(150) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    role ENUM('admin','user') NOT NULL DEFAULT 'user',
                    full_name VARCHAR(120),
                    is_active TINYINT(1) NOT NULL DEFAULT 1,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    last_login DATETIME
                )
            """)

            # Transactions table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    seq BIGINT AUTO_INCREMENT PRIMARY KEY,
                    txn_id VARCHAR(20) NOT NULL UNIQUE,
                    created_at DATETIME(6) NOT NULL,
                    amount DOUBLE NOT NULL,
                    risk_score DOUBLE NOT NULL,
                    is_fraud TINYINT(1) NOT NULL,
                    status ENUM('normal','review','fraud') NOT NULL,
                    card VARCHAR(64) NOT NULL,
                    reasons JSON NOT NULL,
                    model_version VARCHAR(20) NOT NULL,
                    user_id INT NULL,
                    INDEX idx_owner (user_id, seq),
                    INDEX idx_status (status),
                    INDEX idx_risk (risk_score)
                )
            """)

            # Add user_id to older transactions tables if missing
            cur.execute(
                "SHOW COLUMNS FROM transactions LIKE 'user_id'"
            )

            if not cur.fetchone():
                cur.execute("""
                    ALTER TABLE transactions
                    ADD COLUMN user_id INT NULL,
                    ADD INDEX idx_owner (user_id, seq)
                """)

            # ── Default admin creation ─────────────────────

            cur.execute("""
                SELECT id
                FROM users
                WHERE role = 'admin'
                LIMIT 1
            """)

            admin = cur.fetchone()

            if admin is None:

                password = os.getenv("ADMIN_PASSWORD")

                # Local development fallback only
                if (
                    not password
                    and db_config()["host"] in LOCAL_HOSTS
                ):
                    password = "admin123"

                if password:

                    cur.execute("""
                        INSERT INTO users (
                            username,
                            email,
                            password_hash,
                            role,
                            full_name,
                            is_active
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                    """, (
                        "admin",
                        "admin@fraudguard.ai",
                        hash_password(password),
                        "admin",
                        "System Administrator",
                        1,
                    ))

                    print(
                        "Admin account created: "
                        "admin@fraudguard.ai"
                    )

                else:
                    print(
                        "WARNING: No admin account exists. "
                        "Set ADMIN_PASSWORD in Railway Variables."
                    )

            else:
                print("Admin account already exists.")

        conn.commit()

        _schema_ready = True

        print("Database initialized successfully.")

    finally:
        conn.close()


# ── Transaction history ────────────────────────────────────

def _to_record(row: dict) -> dict:

    reasons = row["reasons"]

    if isinstance(reasons, str):
        reasons = json.loads(reasons)

    return {
        "id": row["txn_id"],
        "timestamp": row["created_at"].replace(
            tzinfo=timezone.utc
        ).isoformat(),
        "amount": row["amount"],
        "risk_score": row["risk_score"],
        "is_fraud": bool(row["is_fraud"]),
        "status": row["status"],
        "card": row["card"],
        "reasons": reasons,
        "model_version": row["model_version"],
    }


def _scope(user: TokenData) -> tuple[list, list]:
    """Limit transaction history to the authenticated user."""

    if user.role == "admin":
        return [], []

    if user.id is None:
        raise ValueError(
            "A user id is required to read transactions"
        )

    return ["user_id = %s"], [user.id]


def _where(terms: list) -> str:

    return (
        " WHERE " + " AND ".join(terms)
        if terms
        else ""
    )


def save_transactions(records: list[dict], user_id: int) -> None:
    """Save transaction predictions."""

    if not records:
        return

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.executemany("""
                INSERT INTO transactions (
                    txn_id,
                    created_at,
                    amount,
                    risk_score,
                    is_fraud,
                    status,
                    card,
                    reasons,
                    model_version,
                    user_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, [
                (
                    r["id"],
                    r["created_at"],
                    r["amount"],
                    r["risk_score"],
                    r["is_fraud"],
                    r["status"],
                    r["card"],
                    json.dumps(r["reasons"]),
                    r["model_version"],
                    user_id,
                )
                for r in records
            ])

        conn.commit()

    finally:
        conn.close()


def list_transactions(
    user: TokenData,
    status: str | None,
    search: str | None,
    limit: int,
    offset: int
):
    """Return matching transaction count and paginated records."""

    where, args = _scope(user)

    if status:
        where.append("status = %s")
        args.append(status)

    if search:
        like = (
            "%"
            + search.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
            + "%"
        )

        where.append(
            "(txn_id LIKE %s OR card LIKE %s)"
        )

        args += [like, like]

    clause = _where(where)

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                "SELECT COUNT(*) AS c FROM transactions" + clause,
                args
            )

            total = cur.fetchone()["c"]

            cur.execute(
                """
                SELECT *
                FROM transactions
                """
                + clause
                + """
                ORDER BY seq DESC
                LIMIT %s OFFSET %s
                """,
                args + [limit, offset]
            )

            return total, [
                _to_record(r) for r in cur.fetchall()
            ]

    finally:
        conn.close()


def transaction_stats(user: TokenData) -> dict:
    """Return transaction statistics for the authenticated user."""

    where, args = _scope(user)

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(is_fraud), 0) AS fraud,
                    COALESCE(SUM(status = 'review'), 0) AS review,
                    COALESCE(
                        SUM(IF(is_fraud, amount, 0)),
                        0
                    ) AS blocked
                FROM transactions
            """ + _where(where), args)

            totals = cur.fetchone()

            cur.execute("""
                SELECT
                    HOUR(created_at) AS hour,
                    SUM(NOT is_fraud) AS normal,
                    SUM(is_fraud) AS fraud
                FROM transactions
            """ + _where(where) + """
                GROUP BY HOUR(created_at)
            """, args)

            hourly = {
                r["hour"]: {
                    "normal": int(r["normal"]),
                    "fraud": int(r["fraud"]),
                }
                for r in cur.fetchall()
            }

            cur.execute(
                """
                SELECT *
                FROM transactions
                """
                + _where(where + ["risk_score >= 70"])
                + """
                ORDER BY risk_score DESC, seq DESC
                LIMIT 5
                """,
                args
            )

            alerts = [
                _to_record(r) for r in cur.fetchall()
            ]

    finally:
        conn.close()

    return {
        "total": int(totals["total"]),
        "fraud": int(totals["fraud"]),
        "review": int(totals["review"]),
        "blocked": float(totals["blocked"]),
        "hourly": hourly,
        "alerts": alerts,
    }


# ── User CRUD ──────────────────────────────────────────────

def get_user_by_email(email: str) -> dict | None:

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM users
                WHERE email = %s AND is_active = 1
                """,
                (email,)
            )

            return cur.fetchone()

    finally:
        conn.close()


def get_user_by_username(username: str) -> dict | None:

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT *
                FROM users
                WHERE username = %s AND is_active = 1
                """,
                (username,)
            )

            return cur.fetchone()

    finally:
        conn.close()


def create_user(
    username: str,
    email: str,
    password: str,
    full_name: str,
    role: str = "user"
) -> dict:

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute("""
                INSERT INTO users (
                    username,
                    email,
                    password_hash,
                    role,
                    full_name
                )
                VALUES (%s, %s, %s, %s, %s)
            """, (
                username,
                email,
                hash_password(password),
                role,
                full_name,
            ))

            conn.commit()

            cur.execute(
                "SELECT * FROM users WHERE id = LAST_INSERT_ID()"
            )

            return cur.fetchone()

    finally:
        conn.close()


def update_last_login(user_id: int):

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                """
                UPDATE users
                SET last_login = NOW()
                WHERE id = %s
                """,
                (user_id,)
            )

        conn.commit()

    finally:
        conn.close()


def get_all_users() -> list:

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    id,
                    username,
                    email,
                    role,
                    full_name,
                    is_active,
                    created_at,
                    last_login
                FROM users
                ORDER BY created_at DESC
            """)

            return cur.fetchall()

    finally:
        conn.close()


def email_exists(email: str) -> bool:

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                "SELECT id FROM users WHERE email = %s",
                (email,)
            )

            return cur.fetchone() is not None

    finally:
        conn.close()


def username_exists(username: str) -> bool:

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                "SELECT id FROM users WHERE username = %s",
                (username,)
            )

            return cur.fetchone() is not None

    finally:
        conn.close()


# ── Admin user management ──────────────────────────────────

def get_user_by_id(user_id: int) -> dict | None:
    """Fetch a user by ID, regardless of active status."""

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                "SELECT * FROM users WHERE id = %s",
                (user_id,)
            )

            return cur.fetchone()

    finally:
        conn.close()


def count_active_admins(
    exclude_id: int | None = None
) -> int:
    """Count active administrator accounts."""

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            if exclude_id is not None:

                cur.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM users
                    WHERE role = 'admin'
                    AND is_active = 1
                    AND id != %s
                    """,
                    (exclude_id,)
                )

            else:

                cur.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM users
                    WHERE role = 'admin'
                    AND is_active = 1
                    """
                )

            row = cur.fetchone()

            return row["c"] if row else 0

    finally:
        conn.close()


def set_user_status(
    user_id: int,
    is_active: bool
) -> dict | None:
    """Activate or deactivate a user."""

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                """
                UPDATE users
                SET is_active = %s
                WHERE id = %s
                """,
                (1 if is_active else 0, user_id)
            )

        conn.commit()

        with conn.cursor() as cur:

            cur.execute(
                "SELECT * FROM users WHERE id = %s",
                (user_id,)
            )

            return cur.fetchone()

    finally:
        conn.close()


def set_user_role(
    user_id: int,
    role: str
) -> dict | None:
    """Change a user's role."""

    if role not in ("admin", "user"):
        raise ValueError("Role must be 'admin' or 'user'")

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                """
                UPDATE users
                SET role = %s
                WHERE id = %s
                """,
                (role, user_id)
            )

        conn.commit()

        with conn.cursor() as cur:

            cur.execute(
                "SELECT * FROM users WHERE id = %s",
                (user_id,)
            )

            return cur.fetchone()

    finally:
        conn.close()


def delete_user(user_id: int) -> bool:
    """Permanently delete a user account."""

    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                "DELETE FROM users WHERE id = %s",
                (user_id,)
            )

            deleted = cur.rowcount > 0

        conn.commit()

        return deleted

    finally:
        conn.close()

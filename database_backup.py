from __future__ import annotations

"""
database.py — CreditGuard MySQL Database
=========================================
Handles:
  - MySQL connection via PyMySQL
  - MYSQL_URL connection string
  - Fallback to separate MYSQL environment variables
  - Users table creation
  - CRUD operations for users
"""

import json
import os
from datetime import timezone
from urllib.parse import urlparse, unquote

from dotenv import load_dotenv
import pymysql
import pymysql.cursors

from auth import hash_password, TokenData


# Load .env file
load_dotenv()


def db_config() -> dict:
    """
    Build MySQL configuration.

    Priority:
      1. MYSQL_URL
      2. Separate MYSQLHOST, MYSQLUSER, MYSQLPASSWORD, MYSQLDATABASE
    """

    mysql_url = os.getenv("MYSQL_URL")

    if mysql_url:
        parsed = urlparse(mysql_url)

        if parsed.scheme not in ("mysql", "mysql+pymysql"):
            raise ValueError("MYSQL_URL must use the mysql:// scheme")

        if not parsed.hostname or not parsed.username or not parsed.path:
            raise ValueError("MYSQL_URL is missing required connection details")

        return {
            "host": parsed.hostname,
            "user": unquote(parsed.username),
            "password": unquote(parsed.password or ""),
            "database": unquote(parsed.path.lstrip("/")),
            "port": parsed.port or 3306,
            "charset": "utf8mb4",
            "cursorclass": pymysql.cursors.DictCursor,
            "connect_timeout": 5,
        }

    # Fallback for Railway or separate environment variables
    host = (
        os.getenv("MYSQLHOST")
        or os.getenv("DB_HOST")
        or os.getenv("HOST")
    )

    user = (
        os.getenv("MYSQLUSER")
        or os.getenv("DB_USER")
    )

    password = (
        os.getenv("MYSQLPASSWORD")
        or os.getenv("DB_PASSWORD")
    )

    database = (
        os.getenv("MYSQLDATABASE")
        or os.getenv("DB_NAME")
    )

    port = (
        os.getenv("MYSQLPORT")
        or os.getenv("DB_PORT")
        or "3306"
    )

    missing = []

    if not host:
        missing.append("MYSQLHOST")

    if not user:
        missing.append("MYSQLUSER")

    if not password:
        missing.append("MYSQLPASSWORD")

    if not database:
        missing.append("MYSQLDATABASE")

    if missing:
        raise RuntimeError(
            "Database not configured. Missing: " + ", ".join(missing)
        )

    return {
        "host": host,
        "user": user,
        "password": password,
        "database": database,
        "port": int(port),
        "charset": "utf8mb4",
        "cursorclass": pymysql.cursors.DictCursor,
        "connect_timeout": 5,
    }


def get_connection():
    """Create and return a MySQL database connection."""
    return pymysql.connect(**db_config())


def init_db():
    """Create the users table if it does not already exist."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

        connection.commit()

    finally:
        connection.close()


def create_user(name: str, email: str, password: str):
    """Create a new user account."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            password_hash = hash_password(password)

            cursor.execute(
                """
                INSERT INTO users (name, email, password_hash)
                VALUES (%s, %s, %s)
                """,
                (name, email.lower().strip(), password_hash),
            )

            user_id = cursor.lastrowid

        connection.commit()
        return user_id

    finally:
        connection.close()


def get_user_by_email(email: str):
    """Find a user by email address."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM users
                WHERE email = %s
                LIMIT 1
                """,
                (email.lower().strip(),),
            )

            return cursor.fetchone()

    finally:
        connection.close()


def get_user_by_id(user_id: int):
    """Find a user by ID."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, name, email, created_at
                FROM users
                WHERE id = %s
                LIMIT 1
                """,
                (user_id,),
            )

            return cursor.fetchone()

    finally:
        connection.close()

import os
from urllib.parse import quote

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()


def get_engine(database: str | None = None):
    """Create a PostgreSQL SQLAlchemy connection."""

    database = database or os.getenv("POSTGRES_DATABASE")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")

    if not all([database, user, password]):
        raise ValueError(
            "Missing PostgreSQL configuration. "
            "Check POSTGRES_DATABASE, POSTGRES_USER, "
            "and POSTGRES_PASSWORD in your .env file."
        )

    encoded_user = quote(user, safe="")
    encoded_password = quote(password, safe="")

    sslmode = os.getenv("POSTGRES_SSLMODE", "prefer")

    connection_string = (
        f"postgresql+psycopg2://"
        f"{encoded_user}:{encoded_password}"
        f"@{host}:{port}/{database}"
        f"?sslmode={sslmode}"
    )

    return create_engine(
        connection_string,
        pool_pre_ping=True
    )


def create_database() -> None:
    """Create the target PostgreSQL database if it doesn't exist."""

    target_db = os.getenv("POSTGRES_DATABASE")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    sslmode = os.getenv("POSTGRES_SSLMODE", "prefer")

    if not all([target_db, user, password]):
        raise ValueError("Missing PostgreSQL configuration in .env")

    try:
        conn = psycopg2.connect(
            host=host,
            port=port,
            database="postgres",
            user=user,
            password=password,
            sslmode=sslmode
        )

        conn.autocommit = True

        cursor = conn.cursor()

        try:
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (target_db,)
            )

            if not cursor.fetchone():
                print(f"Creating database '{target_db}'...")

                # Quote the database identifier safely
                safe_db_name = '"' + target_db.replace('"', '""') + '"'
                cursor.execute(f"CREATE DATABASE {safe_db_name}")

                print(f"Database '{target_db}' created successfully.")

            else:
                print(f"Database '{target_db}' already exists.")

        finally:
            cursor.close()
            conn.close()

    except Exception as exc:
        print(f"Failed to create database: {exc}")
        raise

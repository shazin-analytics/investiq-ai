
import os
from pathlib import Path
import psycopg2
from dotenv import load_dotenv

# Load .env from the project folder
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

print("Testing PostgreSQL connection...")

try:
    connection = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        database=os.getenv("POSTGRES_DATABASE"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD")
    )

    print("Database connection successful!")

    cursor = connection.cursor()
    cursor.execute("SELECT current_database();")

    print("Connected database:", cursor.fetchone()[0])

    cursor.close()
    connection.close()

except Exception as error:
    print("Database connection failed:")
    print(error)

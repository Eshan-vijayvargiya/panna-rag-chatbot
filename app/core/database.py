"""
MySQL access (mysql-connector) + table creation.

Tables (created on startup if missing):
  documents      : log of which files were ingested  (BOTH modes)
  chunks         : raw chunk text, keyed by chunk_id  (used in Mode B)
  conversations  : one row per chat session
  messages       : every user/assistant turn (history + logging)
"""
import mysql.connector
from app.core.config import settings


def get_connection():
    """Open a new MySQL connection. Caller closes it."""
    return mysql.connector.connect(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_user,
        password=settings.mysql_password,
        database=settings.mysql_database,
    )


def init_db():
    """Create tables if they don't exist. Safe to run on every startup."""
    conn = get_connection()
    cur = conn.cursor()

    # which files have been ingested (both modes log here)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            document_id  INT AUTO_INCREMENT PRIMARY KEY,
            filename     VARCHAR(255),
            num_chunks   INT,
            storage_mode VARCHAR(1),
            created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # raw chunk text (Mode B stores text here; Mode A leaves this empty)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id     INT AUTO_INCREMENT PRIMARY KEY,
            document_id  INT,
            filename     VARCHAR(255),
            page_number  INT,
            chunk_text   TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id INT AUTO_INCREMENT PRIMARY KEY,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            message_id      INT AUTO_INCREMENT PRIMARY KEY,
            conversation_id INT,
            role            VARCHAR(20),       -- 'user' or 'assistant'
            content         TEXT,
            citation        TEXT,              -- JSON list of citations (assistant rows)
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    cur.close()
    conn.close()

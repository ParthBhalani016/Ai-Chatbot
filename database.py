import sqlite3
import os
from config import DATABASE_PATH
from chatbot.logger import get_logger

logger = get_logger("DatabaseEngine")

DB_NAME = DATABASE_PATH  # Backward compatibility for dashboard.py

def get_db_connection():
    """
    Returns an optimized thread-safe SQLite connection.
    Enables Write-Ahead Logging (WAL) for concurrency.
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as e:
        logger.error(f"Failed to connect to SQLite database at {DATABASE_PATH}: {e}", exc_info=True)
        raise RuntimeError(f"Database connection error: {str(e)}")


def create_table():
    """
    Creates chat_history, chat_sessions, and token_usage tables.
    Runs database schema migrations and registers column indexes.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        # 1. Create chat_history
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                session_id TEXT DEFAULT 'default'
            )
        """)

        # Schema migration: Add session_id if table existed
        try:
            cursor.execute("ALTER TABLE chat_history ADD COLUMN session_id TEXT DEFAULT 'default'")
        except sqlite3.OperationalError:
            pass

        # Create indexes for session lookup performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history (session_id)")

        # 2. Create chat_sessions table for Multi-Session
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            INSERT OR IGNORE INTO chat_sessions (session_id, title)
            VALUES ('default', 'Default Chat')
        """)

        # 3. Create token_usage tracking
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS token_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT DEFAULT 'default',
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                estimated_cost REAL DEFAULT 0.0,
                latency REAL DEFAULT 0.0,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_token_usage_session ON token_usage (session_id)")

        conn.commit()
        logger.info("Database tables initialized/migrated successfully.")
    except sqlite3.Error as e:
        logger.error(f"Failed to create/migrate database tables: {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


def save_message(role, message, session_id="default"):
    """
    Saves a chat message under a specific session_id.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO chat_history (role, message, session_id)
            VALUES (?, ?, ?)
        """, (role, message, session_id))
        conn.commit()
    except sqlite3.Error as e:
        logger.error(f"Failed to save message (role: {role}, session: {session_id}): {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


def load_messages(session_id="default"):
    """
    Loads historical messages belonging to a specific session_id.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT role, message
            FROM chat_history
            WHERE session_id = ?
            ORDER BY id ASC
        """, (session_id,))
        rows = cursor.fetchall()
        return [(row["role"], row["message"]) for row in rows]
    except sqlite3.Error as e:
        logger.error(f"Failed to load messages for session {session_id}: {e}", exc_info=True)
        return []
    finally:
        if conn:
            conn.close()


def clear_chat_history(session_id=None):
    """
    Deletes chat history. If session_id is specified, deletes only that session's messages.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        if session_id:
            cursor.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
            logger.info(f"Cleared chat history for session: {session_id}")
        else:
            cursor.execute("DELETE FROM chat_history")
            logger.info("Cleared entire chat history database.")
        conn.commit()
    except sqlite3.Error as e:
        logger.error(f"Failed to clear chat history: {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


# -----------------------------
# MULTI-SESSION HELPER FUNCTIONS
# -----------------------------

def create_session(session_id, title):
    """
    Registers a new session in chat_sessions.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO chat_sessions (session_id, title)
            VALUES (?, ?)
        """, (session_id, title))
        conn.commit()
        logger.info(f"Session '{session_id}' created/updated with title: {title}")
    except sqlite3.Error as e:
        logger.error(f"Failed to create session {session_id}: {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


def list_sessions():
    """
    Retrieves all active chat sessions sorted by creation time.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT session_id, title, created_at
            FROM chat_sessions
            ORDER BY created_at DESC
        """)
        rows = cursor.fetchall()
        return [(row["session_id"], row["title"], row["created_at"]) for row in rows]
    except sqlite3.Error as e:
        logger.error(f"Failed to list sessions: {e}", exc_info=True)
        return [("default", "Default Chat", "")]
    finally:
        if conn:
            conn.close()


def rename_session(session_id, new_title):
    """
    Renames an existing chat session.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE chat_sessions
            SET title = ?
            WHERE session_id = ?
        """, (new_title, session_id))
        conn.commit()
        logger.info(f"Session '{session_id}' renamed to: {new_title}")
    except sqlite3.Error as e:
        logger.error(f"Failed to rename session {session_id}: {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


def delete_session(session_id):
    """
    Deletes a session and its associated chat history.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
        cursor.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
        cursor.execute("DELETE FROM token_usage WHERE session_id = ?", (session_id,))
        conn.commit()
        logger.info(f"Deleted session '{session_id}' and all associated history.")
    except sqlite3.Error as e:
        logger.error(f"Failed to delete session {session_id}: {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


def search_sessions_by_keyword(keyword):
    """
    Finds all sessions containing a specific query.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT DISTINCT s.session_id, s.title
            FROM chat_sessions s
            JOIN chat_history h ON s.session_id = h.session_id
            WHERE h.message LIKE ?
        """, (f"%{keyword}%",))
        rows = cursor.fetchall()
        return [(row["session_id"], row["title"]) for row in rows]
    except sqlite3.Error as e:
        logger.error(f"Error searching sessions by keyword '{keyword}': {e}", exc_info=True)
        return []
    finally:
        if conn:
            conn.close()


# -----------------------------
# TOKEN USAGE LOGGING
# -----------------------------

def save_token_usage(session_id, prompt_tokens, completion_tokens, cost, latency):
    """
    Saves API usage statistics for cost auditing.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO token_usage (session_id, prompt_tokens, completion_tokens, estimated_cost, latency)
            VALUES (?, ?, ?, ?, ?)
        """, (session_id, prompt_tokens, completion_tokens, cost, latency))
        conn.commit()
    except sqlite3.Error as e:
        logger.error(f"Failed to log token usage metrics: {e}", exc_info=True)
    finally:
        if conn:
            conn.close()


def get_token_usage_stats():
    """
    Aggregates token statistics for display in the dashboard.
    """
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(*),
                SUM(prompt_tokens),
                SUM(completion_tokens),
                SUM(estimated_cost),
                AVG(latency)
            FROM token_usage
        """)
        row = cursor.fetchone()
        
        # Return safe default values if table is empty
        return {
            "total_requests": row[0] or 0,
            "total_prompt_tokens": row[1] or 0,
            "total_completion_tokens": row[2] or 0,
            "total_cost": row[3] or 0.0,
            "average_latency": row[4] or 0.0
        }
    except sqlite3.Error as e:
        logger.error(f"Failed to load token usage stats: {e}", exc_info=True)
        return {
            "total_requests": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cost": 0.0,
            "average_latency": 0.0
        }
    finally:
        if conn:
            conn.close()


if __name__ == "__main__":
    create_table()
    print("Database extended and initialized successfully!")
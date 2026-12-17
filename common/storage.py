import sqlite3
import os

# The database of this device. Another path can be given with the
# FEDSOLACE_DB_PATH environment variable, or passed to each function
# (the federated learning clients do that so each one reads its own data).
DEFAULT_DATABASE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'local_user_data.db')
DATABASE_PATH = os.getenv("FEDSOLACE_DB_PATH", DEFAULT_DATABASE_PATH)


def get_db_connection(db_path: str = None):
    """Creates a database connection."""
    conn = sqlite3.connect(db_path or DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _add_missing_columns(cursor, table: str, columns: dict):
    """Adds columns that older versions of the database do not have."""
    existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, definition in columns.items():
        if name not in existing:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def init_db(db_path: str = None):
    """Initializes the database and creates tables if they don't exist."""
    print(f"Initializing database at: {db_path or DATABASE_PATH}")
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    # Create chat_history table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            encrypted_message TEXT NOT NULL,
            encrypted_reply TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    ''')

    # Create questionnaire_responses table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS questionnaire_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            encrypted_answers TEXT NOT NULL,
            encrypted_risk_assessment TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    ''')

    # user_key: keyed hash of the user id, used to find one user's rows.
    # encrypted_meta: encrypted JSON with sentiment, emotion, label and flags.
    _add_missing_columns(cursor, "chat_history", {"user_key": "TEXT", "encrypted_meta": "TEXT"})
    _add_missing_columns(cursor, "questionnaire_responses", {"user_key": "TEXT"})
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_user_key ON chat_history (user_key)")

    # Accounts and login sessions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    ''')

    conn.commit()
    conn.close()
    print("Database initialized successfully.")


# --- Chat history --- #

def save_chat_message(user_id: str, encrypted_message: str, encrypted_reply: str,
                      user_key: str = None, encrypted_meta: str = None, db_path: str = None) -> int:
    """Saves an encrypted chat message and reply to the database. Returns the row id."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (user_id, encrypted_message, encrypted_reply, user_key, encrypted_meta) "
        "VALUES (?, ?, ?, ?, ?)",
        (user_id, encrypted_message, encrypted_reply, user_key, encrypted_meta)
    )
    message_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return message_id


def get_chat_rows(user_key: str, db_path: str = None):
    """Returns one user's chat rows, oldest first."""
    conn = get_db_connection(db_path)
    rows = conn.execute(
        "SELECT id, encrypted_message, encrypted_reply, encrypted_meta, timestamp "
        "FROM chat_history WHERE user_key = ? ORDER BY id",
        (user_key,)
    ).fetchall()
    conn.close()
    return rows


def get_chat_row(message_id: int, user_key: str, db_path: str = None):
    """Returns one chat row if it belongs to the given user."""
    conn = get_db_connection(db_path)
    row = conn.execute(
        "SELECT id, encrypted_message, encrypted_reply, encrypted_meta, timestamp "
        "FROM chat_history WHERE id = ? AND user_key = ?",
        (message_id, user_key)
    ).fetchone()
    conn.close()
    return row


def update_chat_meta(message_id: int, encrypted_meta: str, db_path: str = None):
    """Replaces the encrypted metadata of one chat row."""
    conn = get_db_connection(db_path)
    conn.execute("UPDATE chat_history SET encrypted_meta = ? WHERE id = ?", (encrypted_meta, message_id))
    conn.commit()
    conn.close()


def delete_chat_rows(user_key: str, db_path: str = None) -> int:
    """Deletes one user's chat rows. Returns how many were deleted."""
    conn = get_db_connection(db_path)
    cursor = conn.execute("DELETE FROM chat_history WHERE user_key = ?", (user_key,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def get_all_chat_rows(db_path: str = None):
    """Returns every chat row in this device's database (used for local training)."""
    conn = get_db_connection(db_path)
    rows = conn.execute(
        "SELECT id, encrypted_message, encrypted_meta FROM chat_history ORDER BY id"
    ).fetchall()
    conn.close()
    return rows


def backfill_user_keys(decrypt_user_id, make_user_key, db_path: str = None) -> int:
    """
    Fills user_key for rows saved before that column existed.
    decrypt_user_id turns the stored user_id back into text, make_user_key hashes it.
    """
    conn = get_db_connection(db_path)
    updated = 0
    for table in ("chat_history", "questionnaire_responses"):
        rows = conn.execute(f"SELECT id, user_id FROM {table} WHERE user_key IS NULL").fetchall()
        for row in rows:
            try:
                user_key = make_user_key(decrypt_user_id(row["user_id"]))
            except Exception:
                continue
            conn.execute(f"UPDATE {table} SET user_key = ? WHERE id = ?", (user_key, row["id"]))
            updated += 1
    conn.commit()
    conn.close()
    return updated


# --- Questionnaires --- #

def save_questionnaire_response(user_id: str, encrypted_answers: str, encrypted_risk: str,
                                user_key: str = None, db_path: str = None):
    """Saves an encrypted questionnaire response to the database."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO questionnaire_responses (user_id, encrypted_answers, encrypted_risk_assessment, user_key) "
        "VALUES (?, ?, ?, ?)",
        (user_id, encrypted_answers, encrypted_risk, user_key)
    )
    conn.commit()
    conn.close()


# --- Accounts and sessions --- #

def create_user(username: str, password_salt: str, password_hash: str, db_path: str = None) -> bool:
    """Creates an account. Returns False if the username is taken."""
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO users (username, password_salt, password_hash) VALUES (?, ?, ?)",
            (username, password_salt, password_hash)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_user(username: str, db_path: str = None):
    conn = get_db_connection(db_path)
    row = conn.execute(
        "SELECT username, password_salt, password_hash FROM users WHERE username = ?", (username,)
    ).fetchone()
    conn.close()
    return row


def create_session(token_hash: str, username: str, expires_at: str, db_path: str = None):
    conn = get_db_connection(db_path)
    conn.execute(
        "INSERT INTO sessions (token_hash, username, expires_at) VALUES (?, ?, ?)",
        (token_hash, username, expires_at)
    )
    conn.commit()
    conn.close()


def get_session(token_hash: str, db_path: str = None):
    conn = get_db_connection(db_path)
    row = conn.execute(
        "SELECT username, expires_at FROM sessions WHERE token_hash = ?", (token_hash,)
    ).fetchone()
    conn.close()
    return row


def delete_session(token_hash: str, db_path: str = None):
    conn = get_db_connection(db_path)
    conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
    conn.commit()
    conn.close()


if __name__ == '__main__':
    # This allows us to run the script directly to initialize the DB
    init_db()

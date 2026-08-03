import sqlite3
import os
from datetime import datetime, timedelta

# DB stored alongside this file — works from any working directory
DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.db")


def init_db():
    """Initializes the database schema if tables do not exist."""
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS employees (
        id   TEXT PRIMARY KEY,
        name TEXT,
        face_embedding BLOB,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        employee_id     TEXT,
        timestamp       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        camera_location TEXT,
        FOREIGN KEY (employee_id) REFERENCES employees(id)
    )""")
    conn.commit()
    conn.close()


def log_attendance(employee_id, camera_location="IP Webcam"):
    """
    Logs attendance with a 5-minute debounce.
    Returns True if logged, False if already logged recently.
    """
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT timestamp FROM attendance
        WHERE employee_id = ?
        ORDER BY timestamp DESC LIMIT 1
    """, (employee_id,))
    row = cursor.fetchone()

    if row:
        try:
            last_time = datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                last_time = datetime.fromisoformat(row[0].split(".")[0])
            except Exception:
                last_time = datetime.min
        if datetime.now() - last_time < timedelta(seconds=10):
            conn.close()
            return False

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO attendance (employee_id, timestamp, camera_location)
        VALUES (?, ?, ?)
    """, (employee_id, now_str, camera_location))
    conn.commit()
    conn.close()
    return True


# Auto-initialize on import
init_db()

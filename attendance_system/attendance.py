import sqlite3
import os
import queue
import threading
import time
from datetime import datetime

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.db")
DEBOUNCE_SECONDS = 10          # you said 5 min in the docstring — set what you actually want
TS_FMT = "%Y-%m-%d %H:%M:%S"

_last_logged = {}              # employee_id -> time.monotonic() of last log
_last_lock = threading.Lock()
_q = queue.Queue(maxsize=1000)


def init_db():
    conn = sqlite3.connect(DB_FILE)
    try:
        conn.execute("PRAGMA journal_mode=WAL")   # persistent; readers no longer block writes
        conn.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            id             TEXT PRIMARY KEY,
            name           TEXT,
            face_embedding BLOB,
            created_at     TIMESTAMP DEFAULT (datetime('now','localtime'))
        )""")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id     TEXT,
            timestamp       TIMESTAMP DEFAULT (datetime('now','localtime')),
            camera_location TEXT,
            FOREIGN KEY (employee_id) REFERENCES employees(id)
        )""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_att_emp_ts
                        ON attendance(employee_id, timestamp)""")
        conn.commit()
    finally:
        conn.close()


def log_attendance(employee_id, camera_location="IP Webcam"):
    """Non-blocking. Returns True if queued for logging, False if debounced."""
    now = time.monotonic()
    with _last_lock:
        last = _last_logged.get(employee_id)
        if last is not None and now - last < DEBOUNCE_SECONDS:
            return False
        _last_logged[employee_id] = now
    try:
        _q.put_nowait((employee_id, datetime.now().strftime(TS_FMT), camera_location))
    except queue.Full:
        print("[DB] Queue full, dropping attendance record")
    return True


def _writer():
    conn = sqlite3.connect(DB_FILE, timeout=30)
    conn.execute("PRAGMA synchronous=NORMAL")    # far fewer SD-card syncs, still safe with WAL
    while True:
        batch = [_q.get()]
        while len(batch) < 100:
            try:
                batch.append(_q.get_nowait())
            except queue.Empty:
                break
        try:
            conn.executemany(
                "INSERT INTO attendance (employee_id, timestamp, camera_location) VALUES (?, ?, ?)",
                batch,
            )
            conn.commit()
        except Exception as e:
            print(f"[DB] Write failed: {e}")
            conn.rollback()


init_db()
threading.Thread(target=_writer, daemon=True).start()
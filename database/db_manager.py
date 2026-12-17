import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import List, Optional


def _database_url() -> Optional[str]:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url.strip()
    try:
        import streamlit as st
        url = st.secrets.get("DATABASE_URL")
        if url:
            return str(url).strip()
        if "database" in st.secrets and st.secrets["database"].get("url"):
            return str(st.secrets["database"]["url"]).strip()
    except Exception:
        pass
    return None


DATABASE_URL = _database_url()
USE_PG = bool(DATABASE_URL)
DB_PATH = os.environ.get("DRIVER_DB_PATH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "visionmate.db")

if USE_PG:
    import psycopg2
    import psycopg2.extras
    from psycopg2 import pool as _pg_pool

    IntegrityError = psycopg2.IntegrityError
    _POOL = None

    def _get_pool():
        global _POOL
        if _POOL is None:
            _POOL = _pg_pool.ThreadedConnectionPool(1, 15, DATABASE_URL, connect_timeout=10,
                                                    keepalives=1, keepalives_idle=30,
                                                    keepalives_interval=10, keepalives_count=3)
        return _POOL

    class _PgResult:

        def __init__(self, cur, is_insert):
            self._cur = cur
            self.lastrowid = cur.fetchone()["id"] if is_insert else None

        def fetchone(self):
            return self._cur.fetchone() if self._cur.description else None

        def fetchall(self):
            return self._cur.fetchall() if self._cur.description else []


    class _PgConn:

        def __init__(self):
            self._raw = None
            self._raw = self._acquire()

        @staticmethod
        def _acquire():
            pl = _get_pool()
            raw = None
            for attempt in range(40):
                try:
                    raw = pl.getconn()
                except _pg_pool.PoolError:
                    time.sleep(0.25)
                    continue
                if raw.closed:
                    pl.putconn(raw, close=True)
                    raw = None
                    continue
                return raw
            raise psycopg2.OperationalError("No database connection available (pool busy)")

        def _release(self, discard=False):
            raw, self._raw = self._raw, None
            if raw is None:
                return
            try:
                if not raw.closed:
                    raw.rollback()
            except Exception:
                discard = True
            try:
                _get_pool().putconn(raw, close=discard or bool(raw.closed))
            except Exception:
                pass

        def execute(self, sql, params=()):
            cur = self._raw.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            sql = sql.replace("?", "%s")
            is_insert = sql.lstrip().upper().startswith("INSERT")
            if is_insert and "RETURNING" not in sql.upper():
                sql += " RETURNING id"
            try:
                try:
                    cur.execute(sql, params)
                except (psycopg2.OperationalError, psycopg2.InterfaceError):
                    self._release(discard=True)
                    self._raw = self._acquire()
                    cur = self._raw.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
                    cur.execute(sql, params)
                return _PgResult(cur, is_insert)
            except Exception:
                self._release()
                raise

        def cursor(self):
            return self

        def commit(self):
            self._raw.commit()

        def close(self):
            self._release()

        def __del__(self):
            try:
                self._release()
            except Exception:
                pass

    def get_connection():
        return _PgConn()
else:
    IntegrityError = sqlite3.IntegrityError

    def get_connection():
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn


_Q = None


def _writer_loop():
    while True:
        sql, params = _Q.get()
        try:
            for attempt in range(3):
                try:
                    conn = get_connection()
                    conn.execute(sql, params)
                    conn.commit()
                    conn.close()
                    break
                except Exception as e:
                    print(f"[DB] background write failed ({attempt + 1}/3): {e}")
                    time.sleep(1.0)
        finally:
            _Q.task_done()


def _write(sql: str, params: tuple):
    global _Q
    if not USE_PG:
        conn = get_connection()
        conn.execute(sql, params)
        conn.commit()
        conn.close()
        return
    if _Q is None:
        import queue
        import threading
        _Q = queue.Queue(maxsize=2000)
        threading.Thread(target=_writer_loop, name="db-writer", daemon=True).start()
    try:
        _Q.put_nowait((sql, params))
    except Exception:
        pass


def flush_writes(timeout: float = 8.0):
    if _Q is None:
        return
    end = time.time() + timeout
    while _Q.unfinished_tasks and time.time() < end:
        time.sleep(0.05)


def _now() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def initialize_database():
    conn = get_connection()
    c = conn.cursor()
    PK = "SERIAL PRIMARY KEY" if USE_PG else "INTEGER PRIMARY KEY AUTOINCREMENT"
    NOW = "to_char(now() at time zone 'utc', 'YYYY-MM-DD HH24:MI:SS')" if USE_PG else "CURRENT_TIMESTAMP"
    c.execute(f"""CREATE TABLE IF NOT EXISTS users (
        id {PK},
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        full_name TEXT,
        created_at TEXT DEFAULT {NOW})""")
    if USE_PG:
        c.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS email TEXT")
    else:
        cols = [r[1] for r in c.execute("PRAGMA table_info(users)").fetchall()]
        if "email" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN email TEXT")
    c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email)")
    c.execute(f"""CREATE TABLE IF NOT EXISTS password_resets (
        id {PK},
        user_id INTEGER NOT NULL,
        token_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id))""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_resets_token ON password_resets(token_hash)")
    c.execute(f"""CREATE TABLE IF NOT EXISTS sessions (
        id {PK},
        user_id INTEGER NOT NULL,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        detector TEXT,
        sensitivity TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id))""")
    c.execute(f"""CREATE TABLE IF NOT EXISTS metrics (
        id {PK},
        session_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        level TEXT,
        score REAL,
        eye_closed INTEGER,
        p_closed REAL,
        ear REAL,
        perclos REAL,
        closure_s REAL,
        mar REAL,
        pitch REAL,
        yawns INTEGER,
        nods INTEGER,
        detector TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id))""")
    c.execute(f"""CREATE TABLE IF NOT EXISTS drowsy_events (
        id {PK},
        session_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        level TEXT,
        reasons TEXT,
        score REAL,
        perclos REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(id))""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_metrics_session ON metrics(session_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_events_session ON drowsy_events(session_id)")
    conn.commit()
    conn.close()


def create_user(username: str, password_hash: str, full_name: str, email: Optional[str] = None) -> int:
    conn = get_connection()
    try:
        cur = conn.execute("INSERT INTO users (username, password_hash, full_name, email) VALUES (?, ?, ?, ?)",
                           (username, password_hash, full_name, email))
        conn.commit()
        return cur.lastrowid
    except IntegrityError:
        return -1
    finally:
        conn.close()


def get_user_by_username(username: str) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_email(email: str) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_password(user_id: int, password_hash: str):
    conn = get_connection()
    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
    conn.commit()
    conn.close()


def create_reset_token(user_id: int, token_hash: str, expires_at: str):
    conn = get_connection()
    conn.execute("DELETE FROM password_resets WHERE user_id = ?", (user_id,))
    conn.execute("INSERT INTO password_resets (user_id, token_hash, created_at, expires_at) VALUES (?, ?, ?, ?)",
                 (user_id, token_hash, _now(), expires_at))
    conn.commit()
    conn.close()


def get_latest_reset_time(user_id: int) -> Optional[str]:
    conn = get_connection()
    row = conn.execute("SELECT MAX(created_at) AS t FROM password_resets WHERE user_id = ?", (user_id,)).fetchone()
    conn.close()
    return row["t"] if row and row["t"] else None


def get_reset_token(token_hash: str) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM password_resets WHERE token_hash = ?", (token_hash,)).fetchone()
    conn.close()
    return dict(row) if row else None


def delete_reset_tokens(user_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM password_resets WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


def start_session(user_id: int, detector: str, sensitivity: str) -> int:
    conn = get_connection()
    cur = conn.execute("INSERT INTO sessions (user_id, started_at, detector, sensitivity) VALUES (?, ?, ?, ?)",
                       (user_id, _now(), detector, sensitivity))
    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return sid


def end_session(session_id: int):
    flush_writes()
    conn = get_connection()
    conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL", (_now(), session_id))
    conn.commit()
    conn.close()


def get_session(session_id: int) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("""
        SELECT s.*,
               (SELECT COUNT(*) FROM sessions x WHERE x.user_id = s.user_id AND x.id <= s.id) AS trip_no
        FROM sessions s WHERE s.id = ?""", (session_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def close_stale_sessions(user_id: int, active_id: Optional[int] = None, max_idle_s: float = 10.0) -> List[int]:
    flush_writes()
    conn = get_connection()
    rows = conn.execute("""
        SELECT s.id, s.started_at,
               (SELECT MAX(m.timestamp) FROM metrics m WHERE m.session_id = s.id) AS last_ts
        FROM sessions s WHERE s.user_id = ? AND s.ended_at IS NULL""", (user_id,)).fetchall()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    closed = []
    for r in rows:
        if active_id is not None and r["id"] == active_id:
            continue
        last = r["last_ts"] if r["last_ts"] and r["last_ts"] > r["started_at"] else r["started_at"]
        try:
            idle = (now - datetime.fromisoformat(last)).total_seconds()
        except ValueError:
            idle = max_idle_s
        if idle >= max_idle_s:
            conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL", (last, r["id"]))
            closed.append(r["id"])
    if closed:
        conn.commit()
    conn.close()
    return closed


def get_sessions(user_id: int, limit: int = 50) -> List[dict]:
    flush_writes()
    conn = get_connection()
    rows = conn.execute("""
        SELECT s.*,
               (SELECT COUNT(*) FROM sessions x WHERE x.user_id = s.user_id AND x.id <= s.id) AS trip_no,
               (SELECT COUNT(*) FROM drowsy_events e WHERE e.session_id = s.id AND e.level = 'Warning') AS n_warning,
               (SELECT COUNT(*) FROM drowsy_events e WHERE e.session_id = s.id AND e.level = 'Danger') AS n_danger,
               (SELECT MAX(score) FROM metrics m WHERE m.session_id = s.id) AS peak_score,
               (SELECT COUNT(*) FROM metrics m WHERE m.session_id = s.id) AS n_samples
        FROM sessions s WHERE s.user_id = ? ORDER BY s.id DESC LIMIT ?""", (user_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_session(session_id: int, user_id: int):
    flush_writes()
    conn = get_connection()
    owner = conn.execute("SELECT user_id FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if owner and owner["user_id"] == user_id:
        conn.execute("DELETE FROM metrics WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM drowsy_events WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
    conn.close()


def save_metric(session_id: int, user_id: int, level: str, score: float, eye_closed: bool, p_closed: Optional[float],
                ear: float, perclos: float, closure_s: float, mar: float, pitch: float, yawns: int, nods: int,
                detector: str, timestamp: Optional[str] = None):
    _write("""INSERT INTO metrics (session_id, user_id, timestamp, level, score, eye_closed, p_closed, ear,
                    perclos, closure_s, mar, pitch, yawns, nods, detector)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                 (session_id, user_id, timestamp or _now(), level, float(score), int(bool(eye_closed)),
                  None if p_closed is None else float(p_closed), float(ear), float(perclos), float(closure_s),
                  float(mar), float(pitch), int(yawns), int(nods), detector))


def save_event(session_id: int, user_id: int, level: str, reasons: List[str], score: float, perclos: float,
               timestamp: Optional[str] = None):
    _write("""INSERT INTO drowsy_events (session_id, user_id, timestamp, level, reasons, score, perclos)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                 (session_id, user_id, timestamp or _now(), level, ", ".join(reasons), float(score), float(perclos)))


def get_metrics(session_id: int) -> List[dict]:
    flush_writes()
    conn = get_connection()
    rows = conn.execute("SELECT * FROM metrics WHERE session_id = ? ORDER BY timestamp ASC, id ASC", (session_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_events(session_id: int) -> List[dict]:
    flush_writes()
    conn = get_connection()
    rows = conn.execute("SELECT * FROM drowsy_events WHERE session_id = ? ORDER BY timestamp ASC, id ASC", (session_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


initialize_database()

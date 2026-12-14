"""Small persistent store for candidate-side dual-encoder vectors.

The IME process is intentionally resident, but the candidate encoder should
not have to rediscover the same word after every restart.  SQLite gives us an
atomic, crash-tolerant dictionary without adding a third-party dependency.
Vectors are stored as float16 blobs and converted to float32 only when they
enter the in-memory scoring cache.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Iterable, Optional

import numpy as np


LOG = logging.getLogger("yamatana_ai_ime.embedding_store")


def _encode_vector_blob(vector: np.ndarray, *, quantize_int8: bool = False) -> bytes:
    vec = np.asarray(vector, dtype=np.float32)
    if not quantize_int8:
        return vec.astype(np.float16).tobytes()
    max_abs = float(np.max(np.abs(vec))) if vec.size else 0.0
    scale = np.float32(max_abs / 127.0 if max_abs > 0.0 else 1.0)
    q = np.clip(np.rint(vec / float(scale)), -127, 127).astype(np.int8)
    return scale.tobytes() + q.tobytes()


def _decode_vector_blob(blob: bytes, dimension: int) -> Optional[np.ndarray]:
    n = len(blob)
    if n == dimension * 2:
        vec = np.frombuffer(blob, dtype=np.float16)
        return vec.astype(np.float32, copy=True) if vec.size == dimension else None
    if n == dimension + 4:
        scale = float(np.frombuffer(blob, dtype=np.float32, count=1)[0])
        q = np.frombuffer(blob, dtype=np.int8, offset=4)
        return (q.astype(np.float32) * scale) if q.size == dimension else None
    return None


class PersistentEmbeddingStore:
    """Model-versioned word -> embedding dictionary backed by SQLite."""

    def __init__(
        self,
        path: str | Path,
        model_key: str,
        *,
        dimension: int = 384,
        read_only: bool = False,
    ) -> None:
        self.path = Path(path)
        self.model_key = str(model_key)
        self.dimension = int(dimension)
        self._read_only = bool(read_only)
        self._lock = threading.RLock()
        self._connection: Optional[sqlite3.Connection] = None
        self._known_words: Optional[set[str]] = None
        self._pending_writes: dict[str, np.ndarray] = {}
        self._write_cond = threading.Condition(self._lock)
        self._write_queue: list[tuple[list[str], np.ndarray, bool]] = []
        self._writer_stop = False
        self._writer_thread: Optional[threading.Thread] = None
        try:
            if read_only:
                self._connection = sqlite3.connect(
                    self.path.resolve().as_uri() + "?mode=ro&immutable=1",
                    uri=True, check_same_thread=False,
                )
                self._connection.execute("PRAGMA mmap_size=1073741824")
                self._connection.execute("PRAGMA cache_size=-65536")
                self._connection.execute("PRAGMA temp_store=MEMORY")
                if self._connection.execute(
                    "SELECT 1 FROM candidate_embeddings WHERE model_key = ? LIMIT 1",
                    (self.model_key,),
                ).fetchone() is None:
                    raise ValueError("dictionary has no vectors for this model")
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(
                str(self.path), timeout=30.0, check_same_thread=False
            )
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS candidate_embeddings (
                    model_key TEXT NOT NULL,
                    word TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (model_key, word)
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_corrections (
                    reading TEXT NOT NULL,
                    context_key TEXT NOT NULL,
                    preferred_surface TEXT NOT NULL,
                    rejected_surface TEXT NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (reading, context_key)
                )
                """
            )
            self._connection.commit()
            # Keep a lightweight in-memory key index for the read-write user store
            # so lookups for unpersisted words avoid SQLite roundtrips entirely.
            rows = self._connection.execute(
                "SELECT word FROM candidate_embeddings WHERE model_key = ?",
                (self.model_key,),
            ).fetchall()
            self._known_words = {str(r[0]) for r in rows}
        except (OSError, sqlite3.Error, ValueError) as exc:
            LOG.warning("candidate embedding store disabled: %s", exc)
            self.close()

    @property
    def enabled(self) -> bool:
        return self._connection is not None

    def missing_words(self, words: Iterable[str]) -> list[str]:
        """Find vectors absent from this model generation without loading blobs."""
        unique = list(dict.fromkeys(str(word) for word in words if str(word)))
        if not unique or self._connection is None:
            return unique
        present: set[str] = set()
        try:
            with self._lock:
                for offset in range(0, len(unique), 400):
                    chunk = unique[offset:offset + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = self._connection.execute(
                        f"SELECT word FROM candidate_embeddings WHERE model_key = ? "
                        f"AND dimension = ? AND length(embedding) IN (?, ?) "
                        f"AND word IN ({placeholders})",
                        [self.model_key, self.dimension, self.dimension * 2, self.dimension + 4, *chunk],
                    ).fetchall()
                    present.update(str(row[0]) for row in rows)
        except sqlite3.Error as exc:
            LOG.warning("could not inspect candidate embedding store: %s", exc)
            return unique
        return [word for word in unique if word not in present]

    def get_many(self, words: Iterable[str]) -> dict[str, np.ndarray]:
        unique = list(dict.fromkeys(str(word) for word in words if str(word)))
        if not unique or self._connection is None:
            return {}
        result: dict[str, np.ndarray] = {}
        try:
            with self._lock:
                if self._pending_writes:
                    remaining = []
                    for word in unique:
                        vec = self._pending_writes.get(word)
                        if vec is not None:
                            result[word] = vec
                        else:
                            remaining.append(word)
                    unique = remaining
                    if not unique:
                        return result
                if self._known_words is not None:
                    unique = [word for word in unique if word in self._known_words]
                    if not unique:
                        return result
                # Stay below SQLite's parameter limit on older Windows builds.
                for offset in range(0, len(unique), 400):
                    chunk = unique[offset:offset + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = self._connection.execute(
                        f"SELECT word, dimension, embedding "
                        f"FROM candidate_embeddings WHERE model_key = ? "
                        f"AND word IN ({placeholders})",
                        [self.model_key, *chunk],
                    ).fetchall()
                    for word, dimension, blob in rows:
                        if int(dimension) != self.dimension:
                            continue
                        vector = _decode_vector_blob(blob, self.dimension)
                        if vector is None:
                            continue
                        result[str(word)] = vector
        except sqlite3.Error as exc:
            LOG.warning("could not read candidate embedding store: %s", exc)
        return result

    def _write_rows_sync(
        self, unique: list[str], values: np.ndarray, quantize_int8: bool
    ) -> None:
        now = time.time()
        rows = [
            (
                self.model_key,
                word,
                self.dimension,
                _encode_vector_blob(vector, quantize_int8=quantize_int8),
                now,
            )
            for word, vector in zip(unique, values)
        ]
        try:
            with self._lock:
                if self._connection is None:
                    return
                self._connection.executemany(
                    """
                    INSERT OR REPLACE INTO candidate_embeddings
                    (model_key, word, dimension, embedding, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._connection.commit()
                if self._known_words is not None:
                    self._known_words.update(unique)
        except sqlite3.Error as exc:
            LOG.warning("could not write candidate embedding store: %s", exc)

    def _async_writer_loop(self) -> None:
        while True:
            with self._lock:
                while not self._write_queue and not self._writer_stop:
                    self._write_cond.wait(timeout=1.0)
                if not self._write_queue and self._writer_stop:
                    return
                items = list(self._write_queue)
                self._write_queue.clear()
            for unique, values, quantize_int8 in items:
                self._write_rows_sync(unique, values, quantize_int8)
                with self._lock:
                    for word in unique:
                        self._pending_writes.pop(word, None)

    def put_many(
        self,
        words: Iterable[str],
        embeddings: np.ndarray,
        *,
        quantize_int8: bool = False,
        async_write: bool = False,
    ) -> None:
        if self._connection is None:
            return
        unique = [str(word) for word in words if str(word)]
        values = np.asarray(embeddings)
        if not unique or values.ndim != 2 or values.shape[0] != len(unique):
            return
        if values.shape[1] != self.dimension:
            LOG.warning("ignoring candidate vectors with dimension %s", values.shape)
            return
        if not async_write:
            self._write_rows_sync(unique, values, quantize_int8)
            return
        copied = np.array(values, dtype=np.float32, copy=True)
        with self._lock:
            if self._connection is None or self._writer_stop:
                return
            for word, vec in zip(unique, copied):
                self._pending_writes[word] = vec
            if self._known_words is not None:
                self._known_words.update(unique)
            self._write_queue.append((unique, copied, quantize_int8))
            if self._writer_thread is None or not self._writer_thread.is_alive():
                self._writer_thread = threading.Thread(
                    target=self._async_writer_loop,
                    name="yamatana-sqlite-writer",
                    daemon=True,
                )
                self._writer_thread.start()
            self._write_cond.notify()

    def load_recent(self, limit: int = 50_000) -> dict[str, np.ndarray]:
        """Bulk-load recent vectors into RAM so live ranking never hits disk."""
        if self._connection is None or limit <= 0:
            return {}
        result: dict[str, np.ndarray] = {}
        try:
            with self._lock:
                rows = self._connection.execute(
                    """
                    SELECT word, dimension, embedding
                    FROM candidate_embeddings
                    WHERE model_key = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (self.model_key, int(limit)),
                ).fetchall()
                for word, dimension, blob in rows:
                    if int(dimension) != self.dimension:
                        continue
                    vector = _decode_vector_blob(blob, self.dimension)
                    if vector is None:
                        continue
                    result[str(word)] = vector
        except sqlite3.Error as exc:
            LOG.warning("could not bulk-load candidate embedding store: %s", exc)
        return result

    def record_user_correction(
        self,
        reading: str,
        context_key: str,
        preferred_surface: str,
        rejected_surface: str = "",
    ) -> None:
        """Persist an explicit human correction so AI never overrides it again."""
        if self._connection is None or not reading or not preferred_surface:
            return
        try:
            with self._lock:
                self._connection.execute(
                    """
                    INSERT INTO user_corrections
                    (reading, context_key, preferred_surface, rejected_surface, hits, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    ON CONFLICT(reading, context_key) DO UPDATE SET
                        preferred_surface = excluded.preferred_surface,
                        rejected_surface = excluded.rejected_surface,
                        hits = CASE
                            WHEN user_corrections.preferred_surface = excluded.preferred_surface
                            THEN user_corrections.hits + 1
                            ELSE 1
                        END,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(reading),
                        str(context_key),
                        str(preferred_surface),
                        str(rejected_surface),
                        time.time(),
                    ),
                )
                self._connection.commit()
        except sqlite3.Error as exc:
            LOG.warning("could not record user correction: %s", exc)

    def load_user_corrections(self, limit: int = 5_000) -> dict[tuple[str, str], str]:
        """Load persisted human corrections into memory."""
        if self._connection is None or limit <= 0:
            return {}
        result: dict[tuple[str, str], str] = {}
        try:
            with self._lock:
                rows = self._connection.execute(
                    """
                    SELECT reading, context_key, preferred_surface
                    FROM user_corrections
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                for reading, context_key, preferred in rows:
                    result[(str(reading), str(context_key))] = str(preferred)
        except sqlite3.Error as exc:
            LOG.warning("could not load user corrections: %s", exc)
        return result

    def list_user_corrections_detailed(self, limit: int = 500) -> list[dict[str, Any]]:
        """Return detailed user correction rows for Settings UI inspection."""
        if self._connection is None or limit <= 0:
            return []
        rows_out: list[dict[str, Any]] = []
        try:
            with self._lock:
                rows = self._connection.execute(
                    """
                    SELECT reading, context_key, preferred_surface, rejected_surface, hits, updated_at
                    FROM user_corrections
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                for reading, context_key, preferred, rejected, hits, updated_at in rows:
                    rows_out.append({
                        "reading": str(reading),
                        "context_key": str(context_key),
                        "preferred_surface": str(preferred),
                        "rejected_surface": str(rejected or ""),
                        "hits": int(hits or 1),
                        "updated_at": float(updated_at or 0.0),
                    })
        except sqlite3.Error as exc:
            LOG.warning("could not list user corrections: %s", exc)
        return rows_out

    def delete_user_correction(self, reading: str, context_key: str) -> bool:
        """Delete one persisted human correction row."""
        if self._connection is None:
            return False
        try:
            with self._lock:
                cur = self._connection.execute(
                    "DELETE FROM user_corrections WHERE reading = ? AND context_key = ?",
                    (str(reading), str(context_key)),
                )
                self._connection.commit()
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            LOG.warning("could not delete user correction: %s", exc)
            return False

    def count(self) -> int:
        if self._connection is None:
            return 0
        try:
            with self._lock:
                row = self._connection.execute(
                    "SELECT COUNT(*) FROM candidate_embeddings WHERE model_key = ?",
                    (self.model_key,),
                ).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            return 0

    def close(self) -> None:
        writer = None
        with self._lock:
            self._writer_stop = True
            self._write_cond.notify_all()
            writer = self._writer_thread
        if writer is not None and writer.is_alive():
            writer.join(timeout=5.0)
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

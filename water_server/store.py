"""Zero-dependency SQLite persistence for Water webserver settings, jobs, eval runs, and logs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional

from water_server.paths import db_path as default_db_path
from water_server.types import EvalRun, JobRecord, LogEntry


class WaterStore:
    def __init__(self, db_path: Path | None = None) -> None:
        db_path = db_path or default_db_path()
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    eta_s REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    message TEXT NOT NULL DEFAULT '',
                    output_path TEXT,
                    checkpointable INTEGER NOT NULL DEFAULT 0,
                    completed_shards INTEGER NOT NULL DEFAULT 0,
                    total_shards INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    drafter_name TEXT,
                    compare_model_name TEXT,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    message TEXT NOT NULL DEFAULT '',
                    prompt TEXT,
                    max_new_tokens INTEGER,
                    prefill_ms REAL,
                    tok_s REAL,
                    tau REAL,
                    step_ms REAL,
                    vram_gb REAL,
                    kl REAL,
                    ppl REAL,
                    top1 REAL,
                    diff_first_idx INTEGER,
                    diff_agree_pct REAL,
                    output_text TEXT,
                    compare_text TEXT,
                    survival_json TEXT
                );
                CREATE TABLE IF NOT EXISTS logs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    level TEXT NOT NULL,
                    source TEXT NOT NULL,
                    message TEXT NOT NULL,
                    job_id TEXT
                );
                """
            )
            self._conn.commit()

    def get_setting(self, key: str, default: object) -> object:
        with self._lock:
            row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return default

    def set_setting(self, key: str, value: object) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )
            self._conn.commit()

    def upsert_job(self, job: JobRecord, config: Optional[dict] = None) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, kind, status, title, progress, eta_s, created_at, updated_at,
                    message, output_path, checkpointable, completed_shards, total_shards, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    progress = excluded.progress,
                    eta_s = excluded.eta_s,
                    updated_at = excluded.updated_at,
                    message = excluded.message,
                    output_path = excluded.output_path,
                    checkpointable = excluded.checkpointable,
                    completed_shards = excluded.completed_shards,
                    total_shards = excluded.total_shards,
                    config_json = COALESCE(excluded.config_json, jobs.config_json)
                """,
                (
                    job.id,
                    job.kind,
                    job.status,
                    job.title,
                    job.progress,
                    job.eta_s,
                    job.created_at,
                    job.updated_at,
                    job.message,
                    job.output_path,
                    int(bool(job.checkpointable)),
                    int(job.completed_shards or 0),
                    int(job.total_shards or 0),
                    json.dumps(config) if config is not None else None,
                ),
            )
            self._conn.commit()

    def list_jobs(self, limit: int = 40) -> List[JobRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            JobRecord(
                id=r["id"],
                kind=r["kind"],
                status=r["status"],
                title=r["title"],
                progress=float(r["progress"]),
                eta_s=float(r["eta_s"]),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
                message=r["message"],
                output_path=r["output_path"],
                checkpointable=bool(r["checkpointable"]),
                completed_shards=int(r["completed_shards"]),
                total_shards=int(r["total_shards"]),
            )
            for r in rows
        ]

    def get_job_config(self, job_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT config_json FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None or not row["config_json"]:
            return None
        return json.loads(row["config_json"])

    def upsert_eval_run(self, run: EvalRun) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_runs (
                    id, mode, model_id, model_name, drafter_name, compare_model_name,
                    status, created_at, updated_at, message, prompt, max_new_tokens,
                    prefill_ms, tok_s, tau, step_ms, vram_gb, kl, ppl, top1,
                    diff_first_idx, diff_agree_pct, output_text, compare_text, survival_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    message = excluded.message,
                    prefill_ms = excluded.prefill_ms,
                    tok_s = excluded.tok_s,
                    tau = excluded.tau,
                    step_ms = excluded.step_ms,
                    vram_gb = excluded.vram_gb,
                    kl = excluded.kl,
                    ppl = excluded.ppl,
                    top1 = excluded.top1,
                    diff_first_idx = excluded.diff_first_idx,
                    diff_agree_pct = excluded.diff_agree_pct,
                    output_text = excluded.output_text,
                    compare_text = excluded.compare_text,
                    survival_json = excluded.survival_json
                """,
                (
                    run.id,
                    run.mode,
                    run.model_id,
                    run.model_name,
                    run.drafter_name,
                    run.compare_model_name,
                    run.status,
                    run.created_at,
                    run.updated_at,
                    run.message,
                    run.prompt,
                    run.max_new_tokens,
                    run.prefill_ms,
                    run.tok_s,
                    run.tau,
                    run.step_ms,
                    run.vram_gb,
                    run.kl,
                    run.ppl,
                    run.top1,
                    run.diff_first_idx,
                    run.diff_agree_pct,
                    run.output_text,
                    run.compare_text,
                    json.dumps(run.survival) if run.survival is not None else None,
                ),
            )
            self._conn.commit()

    def list_eval_runs(self, limit: int = 30) -> List[EvalRun]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_runs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out: List[EvalRun] = []
        for r in rows:
            surv = json.loads(r["survival_json"]) if r["survival_json"] else None
            out.append(
                EvalRun(
                    id=r["id"],
                    mode=r["mode"],
                    model_id=r["model_id"],
                    model_name=r["model_name"],
                    drafter_name=r["drafter_name"],
                    compare_model_name=r["compare_model_name"],
                    status=r["status"],
                    created_at=float(r["created_at"]),
                    updated_at=float(r["updated_at"]),
                    message=r["message"],
                    prompt=r["prompt"],
                    max_new_tokens=r["max_new_tokens"],
                    prefill_ms=r["prefill_ms"],
                    tok_s=r["tok_s"],
                    tau=r["tau"],
                    step_ms=r["step_ms"],
                    vram_gb=r["vram_gb"],
                    kl=r["kl"],
                    ppl=r["ppl"],
                    top1=r["top1"],
                    diff_first_idx=r["diff_first_idx"],
                    diff_agree_pct=r["diff_agree_pct"],
                    output_text=r["output_text"],
                    compare_text=r["compare_text"],
                    survival=surv,
                )
            )
        return out

    def add_log(self, level: str, source: str, message: str, job_id: Optional[str] = None) -> LogEntry:
        ts = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO logs (ts, level, source, message, job_id) VALUES (?, ?, ?, ?, ?)",
                (ts, level, source, message, job_id),
            )
            self._conn.commit()
            seq = int(cur.lastrowid or 0)
        return LogEntry(seq=seq, ts=ts, level=level, source=source, message=message, job_id=job_id)  # type: ignore[arg-type]

    def list_logs(self, limit: int = 200, source: Optional[str] = None, job_id: Optional[str] = None) -> List[LogEntry]:
        clauses: list[str] = []
        params: list[object] = []
        if source:
            clauses.append("source = ?")
            params.append(source)
        if job_id:
            clauses.append("job_id = ?")
            params.append(job_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT seq, ts, level, source, message, job_id FROM logs {where} ORDER BY seq DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [
            LogEntry(
                seq=int(r["seq"]),
                ts=float(r["ts"]),
                level=r["level"],
                source=r["source"],
                message=r["message"],
                job_id=r["job_id"],
            )
            for r in reversed(rows)
        ]

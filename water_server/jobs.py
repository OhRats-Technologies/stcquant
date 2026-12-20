"""GPU lease manager, monotonic SSE event bus, and checkpointable subprocess job runner."""

from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from water_server.store import WaterStore
from water_server.types import EngineLease, JobRecord, QuantJobConfig

ROOT = Path(__file__).resolve().parent.parent


def _find_python() -> str:
    cand = ROOT / ".venv-qwen4" / "bin" / "python"
    if cand.is_file():
        return str(cand)
    return "python3"


class EventBus:
    """Monotonic sequence SSE broadcaster."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._subs: List[queue.Queue] = []

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def emit(self, event: str, payload: dict) -> int:
        with self._lock:
            self._seq += 1
            seq = self._seq
            msg = {"seq": seq, "event": event, "data": payload}
            dead: List[queue.Queue] = []
            for q in self._subs:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subs.remove(q)
            return seq


class JobManager:
    def __init__(self, store: WaterStore, bus: EventBus) -> None:
        self.store = store
        self.bus = bus
        self._lock = threading.Lock()
        self._lease = EngineLease(state="idle", label="Idle")
        self._procs: Dict[str, subprocess.Popen] = {}
        self._jobs: Dict[str, JobRecord] = {j.id: j for j in store.list_jobs(50)}
        self._shard_re = re.compile(r"\[shard\]\s+Wrote\s+trellis2d-(\d+)\.safetensors")

    @property
    def lease(self) -> EngineLease:
        with self._lock:
            return self._lease

    def list_jobs(self) -> List[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.updated_at, reverse=True)[:40]

    def _set_lease(self, lease: EngineLease) -> None:
        with self._lock:
            self._lease = lease
        self.bus.emit("engine.state", lease.to_dict())

    def _log(self, level: str, source: str, message: str, job_id: Optional[str] = None) -> None:
        entry = self.store.add_log(level, source, message, job_id=job_id)
        self.bus.emit("job.log", entry.to_dict())

    def start_quant_job(self, cfg: QuantJobConfig, output_dir: str) -> Tuple[Optional[JobRecord], Optional[str]]:
        with self._lock:
            if self._lease.state != "idle":
                return None, f"GPU is currently busy ({self._lease.label})."

        out_path = os.path.join(os.path.expanduser(output_dir), cfg.output_name)
        os.makedirs(out_path, exist_ok=True)
        jid = uuid.uuid4().hex[:10]
        now = time.time()
        job = JobRecord(
            id=jid,
            kind="quantize",
            status="running",
            title=f"Pack {cfg.output_name}",
            progress=0.0,
            eta_s=0.0,
            created_at=now,
            updated_at=now,
            message="Starting Trellis2D packer...",
            output_path=out_path,
            checkpointable=True,
            completed_shards=0,
            total_shards=0,
        )
        cfg_dict = cfg.to_dict()
        cfg_dict["output_path"] = out_path
        with self._lock:
            self._jobs[jid] = job
        self.store.upsert_job(job, config=cfg_dict)
        self._set_lease(EngineLease(state="quantizing", label=f"Packing {cfg.output_name}", job_id=jid))
        self.bus.emit("job.progress", job.to_dict())

        cmd = [
            _find_python(),
            "-u",
            str(ROOT / "scripts" / "pack_trellis2d.py"),
            "--model",
            cfg.source_path,
            "--out",
            out_path,
            "--dense-rate",
            str(cfg.dense_rate),
            "--moe-rate",
            str(cfg.moe_rate),
            "--mode",
            str(cfg.mode),
        ]
        if cfg.resume:
            cmd.append("--resume")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, cfg.max_threads))
        env["MKL_NUM_THREADS"] = str(max(1, cfg.max_threads))
        if not cfg.gpu_offload:
            env["CUDA_VISIBLE_DEVICES"] = ""

        self._launch_subprocess(jid, cmd, env, source="packer")
        return job, None

    def pause_job(self, job_id: str) -> Tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
        if not job:
            return False, "Job not found."
        if job.status != "running" or proc is None:
            return False, f"Job is not running (status={job.status})."
        try:
            # Graceful SIGTERM flushes partial manifest & frees GPU immediately for checkpointable jobs
            proc.send_signal(signal.SIGTERM)
            job.status = "paused"
            job.updated_at = time.time()
            job.message = "Paused cleanly (partial checkpoint flushed)."
            self.store.upsert_job(job)
            self.bus.emit("job.progress", job.to_dict())
            self._log("info", "packer", f"Paused job {job_id} via SIGTERM", job_id=job_id)
            return True, "Paused"
        except Exception as exc:
            return False, str(exc)

    def resume_job(self, job_id: str, output_dir: str) -> Tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if self._lease.state != "idle":
                return False, f"GPU is currently busy ({self._lease.label})."
        if not job:
            return False, "Job not found."
        if job.status != "paused":
            return False, f"Only paused jobs can be resumed (status={job.status})."
        cfg_dict = self.store.get_job_config(job_id)
        if not cfg_dict:
            return False, "Missing saved job configuration."
        out_path = cfg_dict.get("output_path") or os.path.join(os.path.expanduser(output_dir), cfg_dict["output_name"])
        job.status = "running"
        job.updated_at = time.time()
        job.message = "Resuming from partial checkpoint..."
        self.store.upsert_job(job)
        self._set_lease(EngineLease(state="quantizing", label=f"Resuming {cfg_dict['output_name']}", job_id=job_id))
        self.bus.emit("job.progress", job.to_dict())

        cmd = [
            _find_python(),
            "-u",
            str(ROOT / "scripts" / "pack_trellis2d.py"),
            "--model",
            cfg_dict["source_path"],
            "--out",
            out_path,
            "--dense-rate",
            str(cfg_dict["dense_rate"]),
            "--moe-rate",
            str(cfg_dict["moe_rate"]),
            "--mode",
            str(cfg_dict["mode"]),
            "--resume",
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, int(cfg_dict.get("max_threads", 4))))
        self._launch_subprocess(job_id, cmd, env, source="packer")
        return True, "Resumed"

    def cancel_job(self, job_id: str) -> Tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
        if not job:
            return False, "Job not found."
        if proc is not None and proc.poll() is None:
            proc.kill()
        job.status = "cancelled"
        job.updated_at = time.time()
        job.message = "Cancelled by user."
        self.store.upsert_job(job)
        self.bus.emit("job.progress", job.to_dict())
        self._set_lease(EngineLease(state="idle", label="Idle"))
        self._log("warn", "jobs", f"Cancelled job {job_id}", job_id=job_id)
        return True, "Cancelled"

    def _launch_subprocess(self, job_id: str, cmd: List[str], env: dict, source: str) -> None:
        def _runner() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env,
                    bufsize=1,
                )
            except Exception as exc:
                self._finish_job(job_id, "failed", f"Launch error: {exc}")
                return

            with self._lock:
                self._procs[job_id] = proc
            self._log("info", source, f"Launched: {' '.join(cmd)}", job_id=job_id)

            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                self._log("info", source, line, job_id=job_id)
                m = self._shard_re.search(line)
                if m:
                    with self._lock:
                        j = self._jobs.get(job_id)
                        if j:
                            j.completed_shards = int(m.group(1)) + 1
                            j.updated_at = time.time()
                            j.message = line.strip()
                            self.store.upsert_job(j)
                            self.bus.emit("job.progress", j.to_dict())

            rc = proc.wait()
            with self._lock:
                self._procs.pop(job_id, None)
                j = self._jobs.get(job_id)
                if j and j.status in ("paused", "cancelled"):
                    self._set_lease(EngineLease(state="idle", label="Idle"))
                    return

            if rc == 0:
                self._finish_job(job_id, "completed", "Completed successfully.")
                self.bus.emit("models.changed", {"reason": "job_completed", "job_id": job_id})
            else:
                self._finish_job(job_id, "failed", f"Exited with status {rc}.")

        threading.Thread(target=_runner, daemon=True).start()

    def _finish_job(self, job_id: str, status: str, message: str) -> None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                j.status = status  # type: ignore[assignment]
                j.progress = 1.0 if status == "completed" else j.progress
                j.eta_s = 0.0
                j.updated_at = time.time()
                j.message = message
                self.store.upsert_job(j)
                self.bus.emit("job.progress", j.to_dict())
        self._set_lease(EngineLease(state="idle", label="Idle"))

"""GPU lease manager, monotonic SSE event bus, serving daemon manager, eval runner, and HF downloader."""

from __future__ import annotations

import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from water_server.store import WaterStore
from water_server.types import EngineLease, EvalRun, JobRecord, QuantJobConfig

ROOT = Path(__file__).resolve().parent.parent
SERVE_INTERNAL_PORT = 18080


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

    def close(self) -> None:
        """Wake every SSE subscriber with a None sentinel so handler threads can exit."""
        with self._lock:
            subs, self._subs = self._subs, []
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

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
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._serve_proc: Optional[subprocess.Popen] = None
        self._jobs: Dict[str, JobRecord] = {j.id: j for j in store.list_jobs(50)}
        self._evals: Dict[str, EvalRun] = {r.id: r for r in store.list_eval_runs(30)}
        self._shard_re = re.compile(r"\[shard\]\s+Wrote\s+trellis2d-(\d+)\.safetensors")
        self._pack_re = re.compile(r"\[pack\]\s+(\d+)/(\d+)\s+quantized")
        self._stats_re = re.compile(r"\[server\]\s+done\s+prompt=(\d+)\s+cached=(\d+)\s+gen=(\d+)\s+ttft_ms=([0-9.]+)\s+decode_tok_s=([0-9.]+)\s+tau=([0-9.]+)")
        self.last_serve_stats: Optional[dict] = None

    @property
    def lease(self) -> EngineLease:
        with self._lock:
            return self._lease

    def list_jobs(self) -> List[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.updated_at, reverse=True)[:40]

    def list_eval_runs(self) -> List[EvalRun]:
        with self._lock:
            return sorted(self._evals.values(), key=lambda r: r.updated_at, reverse=True)[:30]

    def _set_lease(self, lease: EngineLease) -> None:
        with self._lock:
            self._lease = lease
        self.bus.emit("engine.state", lease.to_dict())

    def _log(self, level: str, source: str, message: str, job_id: Optional[str] = None) -> None:
        entry = self.store.add_log(level, source, message, job_id=job_id)
        self.bus.emit("job.log", entry.to_dict())

    # ------------------------------------------------------------------
    # Serving Daemon Lifecycle (Milestone 3)
    # ------------------------------------------------------------------
    def start_serve(
        self,
        model_id: str,
        model_name: str,
        model_path: str,
        drafter_id: Optional[str] = None,
        drafter_path: Optional[str] = None,
        max_seq_len: int = 0,
        kv_mode: Optional[str] = None,
        kv_label: Optional[str] = None,
        cpu_embed: bool = False,
        force_unload: bool = False,
    ) -> Tuple[bool, str]:
        with self._lock:
            if self._lease.state == "serving":
                if not force_unload:
                    return False, f"GPU is currently serving ({self._lease.label})."
            elif self._lease.state != "idle":
                return False, f"GPU is currently busy ({self._lease.label})."

        if force_unload:
            self.stop_serve()

        cmd = [
            _find_python(),
            "-u",
            str(ROOT / "scripts" / "serve_water.py"),
            "--model-dir",
            model_path,
            "--model-name",
            model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(SERVE_INTERNAL_PORT),
        ]
        if drafter_path:
            cmd.extend(["--draft-dir", drafter_path])
        if max_seq_len and max_seq_len > 0:
            cmd.extend(["--max-seq-len", str(int(max_seq_len))])
        if cpu_embed:
            cmd.append("--cpu-embed")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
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
            return False, f"Failed to start serve_water.py: {exc}"

        with self._lock:
            self._serve_proc = proc
        self._set_lease(
            EngineLease(
                state="serving",
                label=f"Serving {model_name}",
                model_id=model_id,
                drafter_id=drafter_id,
                serve_port=SERVE_INTERNAL_PORT,
                max_seq_len=max_seq_len if max_seq_len > 0 else None,
                kv_mode=kv_mode,
                kv_label=kv_label,
                cpu_embed=bool(cpu_embed),
            )
        )
        self._log("info", "engine", f"Starting serving daemon for {model_name} on 127.0.0.1:{SERVE_INTERNAL_PORT}")

        def _watch() -> None:
            assert proc.stdout is not None
            in_tb = False
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                low = line.lower()
                if "traceback (most recent call last):" in low:
                    in_tb = True
                is_err = (
                    in_tb
                    or "error" in low
                    or "exception" in low
                    or "out of memory" in low
                    or '" 500 ' in line
                )
                is_warn = (not is_err) and ("warning" in low or "[warn]" in low)
                lvl = "error" if is_err else ("warn" if is_warn else "info")
                if in_tb and line and not line.startswith(" ") and "traceback" not in low:
                    in_tb = False
                self._log(lvl, "engine", line)
                m_st = self._stats_re.search(line)
                if m_st:
                    self.last_serve_stats = {
                        "prompt_tokens": int(m_st.group(1)),
                        "cached_tokens": int(m_st.group(2)),
                        "gen_tokens": int(m_st.group(3)),
                        "ttft_ms": float(m_st.group(4)),
                        "decode_tok_s": float(m_st.group(5)),
                        "tau": float(m_st.group(6)),
                        "ts": time.time(),
                    }
                    self.bus.emit("serve.stats", self.last_serve_stats)
            rc = proc.wait()
            with self._lock:
                if self._serve_proc is proc:
                    self._serve_proc = None
                    if self._lease.state == "serving":
                        self._lease = EngineLease(state="idle", label="Idle")
                        self.bus.emit("engine.state", self._lease.to_dict())
            self._log("info" if rc == 0 else "warn", "engine", f"Serving daemon exited (code={rc})")

        threading.Thread(target=_watch, daemon=True).start()
        return True, f"Serving {model_name}"

    def stop_serve(self) -> Tuple[bool, str]:
        with self._lock:
            proc = self._serve_proc
            self._serve_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=8.0)
            except Exception:
                proc.kill()
        with self._lock:
            if self._lease.state == "serving":
                self._lease = EngineLease(state="idle", label="Idle")
                self.bus.emit("engine.state", self._lease.to_dict())
        self._log("info", "engine", "Stopped serving daemon; GPU lease released.")
        return True, "Stopped"

    # ------------------------------------------------------------------
    # Checkpointable Quantization (Milestone 2)
    # ------------------------------------------------------------------
    def start_quant_job(
        self, cfg: QuantJobConfig, output_dir: str, force_unload: bool = False
    ) -> Tuple[Optional[JobRecord], Optional[str]]:
        with self._lock:
            if self._lease.state == "serving" and force_unload:
                pass
            elif self._lease.state != "idle":
                return None, f"GPU is currently busy ({self._lease.label})."

        if force_unload and self.lease.state == "serving":
            self.stop_serve()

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

        rate_args = (
            ["--target-gib", str(round(float(cfg.target_gib), 4))]
            if cfg.target_gib is not None and float(cfg.target_gib) > 0
            else ["--uniform-rate", str(cfg.dense_rate)]
        )
        cmd = [
            _find_python(),
            "-u",
            str(ROOT / "scripts" / "pack" / "trellis2d.py"),
            "--model-dir",
            cfg.source_path,
            "--out-dir",
            out_path,
            *rate_args,
            "--moe-rate",
            str(cfg.moe_rate),
            "--mode",
            "3" if cfg.mode == "two_sided" else "4",
        ]
        if cfg.resume:
            cmd.append("--resume")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["OMP_NUM_THREADS"] = str(max(1, cfg.max_threads))
        env["MKL_NUM_THREADS"] = str(max(1, cfg.max_threads))
        if not cfg.gpu_offload:
            env["CUDA_VISIBLE_DEVICES"] = ""

        self._launch_quant_subprocess(jid, cmd, env)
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
            proc.send_signal(signal.SIGTERM)
            job.status = "paused"
            job.updated_at = time.time()
            job.message = "Flushing current shard to partial checkpoint..."
            self.store.upsert_job(job)
            self.bus.emit("job.progress", job.to_dict())
            self._log("info", "packer", f"Requested graceful pause for job {job_id}", job_id=job_id)
            return True, "Paused"
        except Exception as exc:
            return False, str(exc)

    def resume_job(self, job_id: str, output_dir: str, force_unload: bool = False) -> Tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if self._lease.state == "serving" and force_unload:
                pass
            elif self._lease.state != "idle":
                return False, f"GPU is currently busy ({self._lease.label})."
        if not job:
            return False, "Job not found."
        if job.status != "paused":
            return False, f"Only paused jobs can be resumed (status={job.status})."
        if force_unload and self.lease.state == "serving":
            self.stop_serve()

        cfg_dict = self.store.get_job_config(job_id)
        if not cfg_dict:
            return False, "Missing saved job configuration."
        out_path = cfg_dict.get("output_path") or os.path.join(os.path.expanduser(output_dir), cfg_dict["output_name"])
        job.status = "running"
        job.updated_at = time.time()
        job.message = "Resuming from trellis2d_manifest.partial.json..."
        self.store.upsert_job(job)
        self._set_lease(EngineLease(state="quantizing", label=f"Resuming {cfg_dict['output_name']}", job_id=job_id))
        self.bus.emit("job.progress", job.to_dict())

        r_tgib = cfg_dict.get("target_gib")
        rate_args = (
            ["--target-gib", str(round(float(r_tgib), 4))]
            if r_tgib is not None and float(r_tgib) > 0
            else ["--uniform-rate", str(cfg_dict["dense_rate"])]
        )
        cmd = [
            _find_python(),
            "-u",
            str(ROOT / "scripts" / "pack" / "trellis2d.py"),
            "--model-dir",
            cfg_dict["source_path"],
            "--out-dir",
            out_path,
            *rate_args,
            "--moe-rate",
            str(cfg_dict["moe_rate"]),
            "--mode",
            "3" if str(cfg_dict.get("mode", "one_sided")) in ("two_sided", "3") else "4",
            "--resume",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["OMP_NUM_THREADS"] = str(max(1, int(cfg_dict.get("max_threads", 4))))
        self._launch_quant_subprocess(job_id, cmd, env)
        return True, "Resumed"

    def cancel_job(self, job_id: str) -> Tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
            cflag = self._cancel_flags.get(job_id)
        if not job:
            return False, "Job not found."
        if cflag is not None:
            cflag.set()
        if proc is not None and proc.poll() is None:
            proc.kill()
        job.status = "cancelled"
        job.updated_at = time.time()
        job.message = "Cancelled by user."
        self.store.upsert_job(job)
        self.bus.emit("job.progress", job.to_dict())
        if job.kind in ("quantize", "eval"):
            self._set_lease(EngineLease(state="idle", label="Idle"))
        self._log("warn", "jobs", f"Cancelled job {job_id}", job_id=job_id)
        return True, "Cancelled"

    def _launch_quant_subprocess(self, job_id: str, cmd: List[str], env: dict) -> None:
        t_start = time.time()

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
            self._log("info", "packer", f"Launched: {' '.join(cmd)}", job_id=job_id)

            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                self._log("info", "packer", line, job_id=job_id)
                updated = False
                m_s = self._shard_re.search(line)
                m_p = self._pack_re.search(line)
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j:
                        if m_s:
                            j.completed_shards = int(m_s.group(1)) + 1
                            j.message = line.strip()
                            updated = True
                        elif m_p:
                            done_n, tot_n = int(m_p.group(1)), max(1, int(m_p.group(2)))
                            j.progress = round(min(0.99, done_n / tot_n), 3)
                            elapsed = max(0.1, time.time() - t_start)
                            j.eta_s = round(elapsed * (tot_n - done_n) / max(done_n, 1), 1)
                            j.message = line.strip()
                            updated = True
                        if updated:
                            j.updated_at = time.time()
                            self.store.upsert_job(j)
                            self.bus.emit("job.progress", j.to_dict())

            rc = proc.wait()
            with self._lock:
                self._procs.pop(job_id, None)
                j = self._jobs.get(job_id)
                if j and j.status in ("paused", "cancelled"):
                    if j.status == "paused":
                        j.message = "Paused cleanly (partial checkpoint saved)."
                        j.updated_at = time.time()
                        self.store.upsert_job(j)
                        self.bus.emit("job.progress", j.to_dict())
                    self._set_lease(EngineLease(state="idle", label="Idle"))
                    self.bus.emit("models.changed", {"reason": "job_paused", "job_id": job_id})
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
                release = j.kind in ("quantize", "eval")
            else:
                release = True
        if release:
            self._set_lease(EngineLease(state="idle", label="Idle"))

    # ------------------------------------------------------------------
    # Scientific Evaluation Runner (Milestone 4)
    # ------------------------------------------------------------------
    def start_eval(
        self,
        mode: str,
        model_id: str,
        model_name: str,
        model_path: str,
        drafter_name: Optional[str] = None,
        drafter_path: Optional[str] = None,
        compare_model_name: Optional[str] = None,
        compare_model_path: Optional[str] = None,
        prompt: str = "",
        max_new_tokens: int = 256,
        force_unload: bool = False,
    ) -> Tuple[Optional[EvalRun], Optional[str]]:
        with self._lock:
            if self._lease.state == "serving" and force_unload:
                pass
            elif self._lease.state != "idle":
                return None, f"GPU is currently busy ({self._lease.label})."

        if force_unload and self.lease.state == "serving":
            self.stop_serve()

        rid = uuid.uuid4().hex[:10]
        now = time.time()
        run = EvalRun(
            id=rid,
            mode=mode,  # type: ignore[arg-type]
            model_id=model_id,
            model_name=model_name,
            drafter_name=drafter_name,
            compare_model_name=compare_model_name,
            status="running",
            created_at=now,
            updated_at=now,
            message=f"Starting {mode} evaluation...",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            output_text="",
        )
        with self._lock:
            self._evals[rid] = run
        self.store.upsert_eval_run(run)
        self._set_lease(EngineLease(state="evaluating", label=f"Evaluating {model_name} ({mode})", job_id=rid))
        self.bus.emit("eval.progress", run.to_dict())

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)

        if mode in ("probe", "diff"):
            cmd = [
                _find_python(),
                "-u",
                str(ROOT / "water_server" / "eval_worker.py"),
                "--mode",
                mode,
                "--model-a",
                model_path,
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(max_new_tokens),
            ]
            if drafter_path:
                cmd.extend(["--drafter-a", drafter_path])
            if compare_model_path:
                cmd.extend(["--model-b", compare_model_path])
        else:
            cmd = [
                _find_python(),
                "-u",
                str(ROOT / "scripts" / "eval" / "water_matched_2x2048.py"),
                "--model-dir",
                model_path,
            ]

        def _worker() -> None:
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
                self._finish_eval(rid, "failed", f"Launch error: {exc}")
                return

            self._log("info", "eval", f"Started eval {rid} ({mode}) for {model_name}", job_id=rid)
            assert proc.stdout is not None
            kl_re = re.compile(r"KL[=:\s]+([0-9.]+)")
            ppl_re = re.compile(r"PPL[=:\s]+([0-9.]+)")
            top1_re = re.compile(r"Top-?1[=:\s]+([0-9.]+)")

            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        ev = json.loads(line)
                    except Exception:
                        self._log("info", "eval", line, job_id=rid)
                        continue
                    etype = ev.get("event")
                    with self._lock:
                        r = self._evals[rid]
                        r.updated_at = time.time()
                        if etype == "status":
                            r.message = str(ev.get("message", ""))
                        elif etype == "token":
                            r.output_text = (r.output_text or "") + str(ev.get("text", ""))
                            r.tok_s = ev.get("tok_s")
                            r.tau = ev.get("tau")
                            r.step_ms = ev.get("step_ms")
                            r.prefill_ms = ev.get("prefill_ms")
                            r.message = f"{ev.get('n_tokens', 0)} tok · {r.tok_s} tok/s"
                        elif etype == "done":
                            for k in ("output_text", "compare_text", "prefill_ms", "tok_s", "tau", "step_ms", "vram_gb", "diff_first_idx", "diff_agree_pct"):
                                if k in ev:
                                    setattr(r, k, ev[k])
                            r.status = "completed"
                            r.message = "Completed"
                        self.store.upsert_eval_run(r)
                        self.bus.emit("eval.progress", r.to_dict())
                else:
                    self._log("info", "eval", line, job_id=rid)
                    m_kl = kl_re.search(line)
                    m_ppl = ppl_re.search(line)
                    m_t1 = top1_re.search(line)
                    if m_kl or m_ppl or m_t1:
                        with self._lock:
                            r = self._evals[rid]
                            if m_kl:
                                r.kl = float(m_kl.group(1))
                            if m_ppl:
                                r.ppl = float(m_ppl.group(1))
                            if m_t1:
                                r.top1 = float(m_t1.group(1))
                            r.updated_at = time.time()
                            r.message = line
                            self.store.upsert_eval_run(r)
                            self.bus.emit("eval.progress", r.to_dict())

            rc = proc.wait()
            with self._lock:
                r = self._evals[rid]
                if r.status == "running":
                    if rc == 0:
                        r.status = "completed"
                        r.message = "Completed"
                    else:
                        r.status = "failed"
                        r.message = f"Exited with status {rc}"
                    r.updated_at = time.time()
                    self.store.upsert_eval_run(r)
                    self.bus.emit("eval.result", r.to_dict())
            self._set_lease(EngineLease(state="idle", label="Idle"))

        threading.Thread(target=_worker, daemon=True).start()
        return run, None

    def _finish_eval(self, rid: str, status: str, message: str) -> None:
        with self._lock:
            r = self._evals.get(rid)
            if r:
                r.status = status  # type: ignore[assignment]
                r.message = message
                r.updated_at = time.time()
                self.store.upsert_eval_run(r)
                self.bus.emit("eval.result", r.to_dict())
        self._set_lease(EngineLease(state="idle", label="Idle"))

    # ------------------------------------------------------------------
    # Pure-Stdlib Hugging Face Downloader (Milestone 5)
    # ------------------------------------------------------------------
    def start_download(
        self,
        repo_id: str,
        target_root: str,
        subdir: str = "",
        hf_token: str = "",
        allow_non_bf16: bool = False,
    ) -> Tuple[Optional[JobRecord], Optional[str]]:
        repo_id = repo_id.strip().strip("/")
        if "/" not in repo_id:
            return None, "Repository ID must be in 'org/name' format."

        repo_short = repo_id.split("/")[-1]
        sub_clean = subdir.strip("/").split("/")[-1] if subdir.strip() else ""
        if sub_clean:
            local_name = sub_clean if repo_short.lower() in sub_clean.lower() else f"{repo_short}-{sub_clean}"
        else:
            local_name = repo_short
        dest_dir = Path(os.path.expanduser(target_root)) / local_name
        jid = uuid.uuid4().hex[:10]
        now = time.time()
        job = JobRecord(
            id=jid,
            kind="download",
            status="running",
            title=f"Download {repo_id}" + (f"/{subdir}" if subdir else ""),
            progress=0.0,
            eta_s=0.0,
            created_at=now,
            updated_at=now,
            message="Fetching file tree from Hugging Face...",
            output_path=str(dest_dir),
            checkpointable=False,
            completed_shards=0,
            total_shards=0,
        )
        cflag = threading.Event()
        with self._lock:
            self._jobs[jid] = job
            self._cancel_flags[jid] = cflag
        self.store.upsert_job(job)
        self.bus.emit("job.progress", job.to_dict())

        def _worker() -> None:
            headers = {"User-Agent": "OhRats-Water/1.0"}
            if hf_token:
                headers["Authorization"] = f"Bearer {hf_token}"
            tree_path = f"/{urllib.parse.quote(subdir.strip('/'))}" if subdir.strip() else ""
            api_url = f"https://huggingface.co/api/models/{repo_id}/tree/main{tree_path}?recursive=true"
            try:
                req = urllib.request.Request(api_url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    items = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                self._finish_job(jid, "failed", f"HF API error: {exc}")
                return

            files = [it for it in items if it.get("type") == "file"]
            if not files:
                self._finish_job(jid, "failed", "No files found at that repository path.")
                return

            names = [str(f.get("path", "")) for f in files]
            has_st = any(n.endswith(".safetensors") for n in names)
            has_gguf = any(n.endswith(".gguf") for n in names)
            if has_gguf and not has_st and not allow_non_bf16:
                self._finish_job(
                    jid,
                    "failed",
                    "GGUF-only repository rejected. Water requires raw BF16 safetensors or native Water quants.",
                )
                return

            dest_dir.mkdir(parents=True, exist_ok=True)
            total_bytes = sum(int(f.get("size", 0)) for f in files) or 1
            done_bytes = 0
            t0 = time.time()
            prefix = subdir.strip("/") + "/" if subdir.strip() else ""

            with self._lock:
                j = self._jobs[jid]
                j.total_shards = len(files)
                self.store.upsert_job(j)

            for idx, f_info in enumerate(files):
                if cflag.is_set():
                    return
                rpath = str(f_info["path"])
                rel = rpath[len(prefix) :] if prefix and rpath.startswith(prefix) else rpath
                out_f = dest_dir / rel
                out_f.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(rpath)}"
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=60) as resp, open(out_f, "wb") as fp:
                        while True:
                            if cflag.is_set():
                                return
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fp.write(chunk)
                            done_bytes += len(chunk)
                            elapsed = max(0.1, time.time() - t0)
                            rate = done_bytes / elapsed
                            eta = (total_bytes - done_bytes) / max(rate, 1.0)
                            with self._lock:
                                j = self._jobs[jid]
                                j.progress = round(min(0.99, done_bytes / total_bytes), 3)
                                j.eta_s = round(eta, 1)
                                j.completed_shards = idx + 1
                                j.message = f"{rel} ({done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB)"
                                j.updated_at = time.time()
                                self.bus.emit("job.progress", j.to_dict())
                except Exception as exc:
                    self._finish_job(jid, "failed", f"Download failed on {rel}: {exc}")
                    return

            self._finish_job(jid, "completed", f"Downloaded {len(files)} files ({done_bytes/1e9:.2f} GB).")
            self.bus.emit("models.changed", {"reason": "download_completed", "job_id": jid})

        threading.Thread(target=_worker, daemon=True).start()
        return job, None

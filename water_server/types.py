"""AUTO-GENERATED from schemas/water.schema.json by scripts/gen_types.py. Do not edit manually."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

@dataclass
class HardwareSnapshot:
    ts: float
    gpu_name: str
    vram_used_gb: float
    vram_total_gb: float
    gpu_util_pct: float
    gpu_temp_c: float
    ram_used_gb: float
    ram_total_gb: float
    swap_used_gb: float
    swap_total_gb: float
    cpu_cores: int
    cpu_used_pct: float
    disk_free_gb: float

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class ModelEntry:
    id: str
    name: str
    org: str
    path: str
    kind: Literal['water_quant', 'water_drafter', 'base_bf16']
    size_gb: float
    model_type: str
    fits_vram: Literal['fits', 'tight', 'exceeds', 'base_only']
    has_manifest: bool
    mtime: float
    gpu_weights_gb: Optional[float] = None
    cpu_offload_gb: Optional[float] = None
    embed_gb: Optional[float] = None
    cpu_embed_forced: Optional[bool] = None
    arch: Optional[str] = None
    params_b: Optional[float] = None
    has_pack_report: Optional[bool] = None
    rate_summary: Optional[str] = None
    compatible_drafter: Optional[str] = None
    n_shards: Optional[int] = None
    is_partial: Optional[bool] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class QuantJobConfig:
    source_path: str
    output_name: str
    dense_rate: float
    moe_rate: float
    mode: Literal['one_sided', 'two_sided']
    max_threads: int
    max_ram_gb: float
    gpu_offload: bool
    resume: Optional[bool] = None
    target_gib: Optional[float] = None
    desired_context: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class QuantPreflight:
    est_output_gb: float
    est_peak_ram_gb: float
    est_peak_vram_gb: float
    est_duration_min: float
    severity: Literal['ok', 'warn', 'critical']
    warnings: list[str]
    disk_free_gb: float
    ram_free_gb: float
    vram_total_gb: float
    source_bits: Optional[float] = None
    dense_frac: Optional[float] = None
    moe_frac: Optional[float] = None
    meta_overhead_gb: Optional[float] = None
    min_output_gb: Optional[float] = None
    source_size_gb: Optional[float] = None
    gpu_weights_gb: Optional[float] = None
    runtime_vram_gb: Optional[float] = None
    runtime_overhead_gb: Optional[float] = None
    headroom_gb: Optional[float] = None
    min_gpu_gb: Optional[float] = None
    max_gpu_gb: Optional[float] = None
    avg_dense_bpw: Optional[float] = None
    avg_moe_bpw: Optional[float] = None
    avg_quant_bpw: Optional[float] = None
    avg_bpw: Optional[float] = None
    min_avg_bpw: Optional[float] = None
    max_avg_bpw: Optional[float] = None
    rate_counts: Optional[object] = None
    rate_gib: Optional[object] = None
    supported_dense_rates: Optional[list[float]] = None
    moe_rate_used: Optional[float] = None
    dense_gb: Optional[float] = None
    embed_gb: Optional[float] = None
    other_gpu_gb: Optional[float] = None
    moe_gb: Optional[float] = None
    vision_gb: Optional[float] = None
    cpu_table_gb: Optional[float] = None
    max_context: Optional[int] = None
    kv_label: Optional[str] = None
    native_max_context: Optional[int] = None
    bf16_max_context: Optional[int] = None
    bf16_kv_gb: Optional[float] = None
    k4v2_max_context: Optional[int] = None
    k4v2_kv_gb: Optional[float] = None
    supports_quant_kv: Optional[bool] = None
    desired_context: Optional[int] = None
    desired_kv_gb: Optional[float] = None
    desired_kv_mode: Optional[str] = None
    desired_kv_label: Optional[str] = None
    hw_calibrated: Optional[bool] = None
    est_tok_s: Optional[float] = None
    est_prefill_tok_s: Optional[float] = None
    bf16_tok_s: Optional[float] = None
    speedup_vs_bf16: Optional[float] = None
    hbm_bw_gbs: Optional[float] = None
    is_drafter: Optional[bool] = None
    draft_step_ms: Optional[float] = None
    weight_snr_db: Optional[float] = None
    shannon_gap_db: Optional[float] = None
    uniform_mse_gain_pct: Optional[float] = None
    kkt_moe_gap_bpw: Optional[float] = None
    fisher_calibrated: Optional[bool] = None
    kl_pred: Optional[float] = None
    speed_curve: Optional[list[object]] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class JobRecord:
    id: str
    kind: Literal['quantize', 'serve', 'eval', 'download']
    status: Literal['queued', 'running', 'paused', 'completed', 'failed', 'cancelled']
    title: str
    progress: float
    eta_s: float
    created_at: float
    updated_at: float
    message: str
    output_path: Optional[str] = None
    checkpointable: Optional[bool] = None
    completed_shards: Optional[int] = None
    total_shards: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class EvalRun:
    id: str
    mode: Literal['probe', 'kl', 'diff']
    model_id: str
    model_name: str
    status: Literal['running', 'completed', 'failed', 'cancelled']
    created_at: float
    updated_at: float
    message: str
    drafter_name: Optional[str] = None
    compare_model_name: Optional[str] = None
    prompt: Optional[str] = None
    max_new_tokens: Optional[int] = None
    prefill_ms: Optional[float] = None
    tok_s: Optional[float] = None
    tau: Optional[float] = None
    step_ms: Optional[float] = None
    vram_gb: Optional[float] = None
    kl: Optional[float] = None
    ppl: Optional[float] = None
    top1: Optional[float] = None
    diff_first_idx: Optional[int] = None
    diff_agree_pct: Optional[float] = None
    output_text: Optional[str] = None
    compare_text: Optional[str] = None
    survival: Optional[list[float]] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class LogEntry:
    seq: int
    ts: float
    level: Literal['info', 'warn', 'error', 'debug']
    source: str
    message: str
    job_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class SettingsView:
    model_dirs: list[str]
    output_dir: str
    include_hf_cache: bool
    hf_cache_path: str
    env_path: str
    host: str
    port: int
    hf_token_configured: bool
    password_configured: bool
    api_key_configured: bool

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class EngineLease:
    state: Literal['idle', 'serving', 'quantizing', 'evaluating']
    label: str
    model_id: Optional[str] = None
    drafter_id: Optional[str] = None
    job_id: Optional[str] = None
    vram_gb: Optional[float] = None
    serve_port: Optional[int] = None
    max_seq_len: Optional[int] = None
    kv_mode: Optional[str] = None
    kv_label: Optional[str] = None
    cpu_embed: Optional[bool] = None

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class AppSnapshot:
    seq: int
    lease: EngineLease
    hardware: HardwareSnapshot
    models: list[ModelEntry]
    jobs: list[JobRecord]
    eval_runs: list[EvalRun]
    settings: SettingsView

    def to_dict(self) -> dict:
        return asdict(self)

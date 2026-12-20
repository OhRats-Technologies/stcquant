/* AUTO-GENERATED from schemas/water.schema.json by scripts/gen_types.py. Do not edit manually. */

export interface HardwareSnapshot {
  ts: number;
  gpu_name: string;
  vram_used_gb: number;
  vram_total_gb: number;
  gpu_util_pct: number;
  gpu_temp_c: number;
  ram_used_gb: number;
  ram_total_gb: number;
  swap_used_gb: number;
  swap_total_gb: number;
  cpu_cores: number;
  cpu_used_pct: number;
  disk_free_gb: number;
}

export interface ModelEntry {
  id: string;
  name: string;
  org: string;
  path: string;
  kind: "water_quant" | "water_drafter" | "base_bf16";
  size_gb: number;
  model_type: string;
  arch?: string;
  params_b?: number;
  fits_vram: "fits" | "tight" | "exceeds" | "base_only";
  has_manifest: boolean;
  has_pack_report?: boolean;
  rate_summary?: string;
  compatible_drafter?: string;
  mtime: number;
  n_shards?: number;
  is_partial?: boolean;
}

export interface QuantJobConfig {
  source_path: string;
  output_name: string;
  dense_rate: number;
  moe_rate: number;
  mode: number;
  max_threads: number;
  max_ram_gb: number;
  gpu_offload: boolean;
  resume?: boolean;
}

export interface QuantPreflight {
  est_output_gb: number;
  est_peak_ram_gb: number;
  est_peak_vram_gb: number;
  est_duration_min: number;
  severity: "ok" | "warn" | "critical";
  warnings: string[];
  disk_free_gb: number;
  ram_free_gb: number;
  vram_total_gb: number;
}

export interface JobRecord {
  id: string;
  kind: "quantize" | "serve" | "eval" | "download";
  status: "queued" | "running" | "paused" | "completed" | "failed" | "cancelled";
  title: string;
  progress: number;
  eta_s: number;
  created_at: number;
  updated_at: number;
  message: string;
  output_path?: string;
  checkpointable?: boolean;
  completed_shards?: number;
  total_shards?: number;
}

export interface EvalRun {
  id: string;
  mode: "probe" | "kl" | "diff";
  model_id: string;
  model_name: string;
  drafter_name?: string;
  compare_model_name?: string;
  status: "running" | "completed" | "failed" | "cancelled";
  created_at: number;
  updated_at: number;
  message: string;
  prompt?: string;
  max_new_tokens?: number;
  prefill_ms?: number;
  tok_s?: number;
  tau?: number;
  step_ms?: number;
  vram_gb?: number;
  kl?: number;
  ppl?: number;
  top1?: number;
  diff_first_idx?: number;
  diff_agree_pct?: number;
  output_text?: string;
  compare_text?: string;
  survival?: number[];
}

export interface LogEntry {
  seq: number;
  ts: number;
  level: "info" | "warn" | "error" | "debug";
  source: string;
  message: string;
  job_id?: string;
}

export interface SettingsView {
  model_dirs: string[];
  output_dir: string;
  include_hf_cache: boolean;
  hf_cache_path: string;
  env_path: string;
  host: string;
  port: number;
  hf_token_configured: boolean;
  password_configured: boolean;
  api_key_configured: boolean;
}

export interface EngineLease {
  state: "idle" | "serving" | "quantizing" | "evaluating";
  label: string;
  model_id?: string;
  drafter_id?: string;
  job_id?: string;
  vram_gb?: number;
  serve_port?: number;
}

export interface AppSnapshot {
  seq: number;
  lease: EngineLease;
  hardware: HardwareSnapshot;
  models: ModelEntry[];
  jobs: JobRecord[];
  eval_runs: EvalRun[];
  settings: SettingsView;
}

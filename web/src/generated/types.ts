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
  gpu_weights_gb?: number;
  cpu_offload_gb?: number;
  embed_gb?: number;
  cpu_embed_forced?: boolean;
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
  mode: "one_sided" | "two_sided";
  max_threads: number;
  max_ram_gb: number;
  gpu_offload: boolean;
  resume?: boolean;
  target_gib?: number;
  desired_context?: number;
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
  source_bits?: number;
  dense_frac?: number;
  moe_frac?: number;
  meta_overhead_gb?: number;
  min_output_gb?: number;
  source_size_gb?: number;
  gpu_weights_gb?: number;
  runtime_vram_gb?: number;
  runtime_overhead_gb?: number;
  headroom_gb?: number;
  min_gpu_gb?: number;
  max_gpu_gb?: number;
  avg_dense_bpw?: number;
  avg_moe_bpw?: number;
  avg_quant_bpw?: number;
  avg_bpw?: number;
  min_avg_bpw?: number;
  max_avg_bpw?: number;
  rate_counts?: unknown;
  rate_gib?: unknown;
  supported_dense_rates?: number[];
  moe_rate_used?: number;
  dense_gb?: number;
  embed_gb?: number;
  other_gpu_gb?: number;
  moe_gb?: number;
  vision_gb?: number;
  cpu_table_gb?: number;
  max_context?: number;
  kv_label?: string;
  native_max_context?: number;
  bf16_max_context?: number;
  bf16_kv_gb?: number;
  k4v2_max_context?: number;
  k4v2_kv_gb?: number;
  supports_quant_kv?: boolean;
  desired_context?: number;
  desired_kv_gb?: number;
  desired_kv_mode?: string;
  desired_kv_label?: string;
  hw_calibrated?: boolean;
  est_tok_s?: number;
  est_prefill_tok_s?: number;
  bf16_tok_s?: number;
  speedup_vs_bf16?: number;
  hbm_bw_gbs?: number;
  is_drafter?: boolean;
  draft_step_ms?: number;
  weight_snr_db?: number;
  shannon_gap_db?: number;
  uniform_mse_gain_pct?: number;
  kkt_moe_gap_bpw?: number;
  fisher_calibrated?: boolean;
  kl_pred?: number;
  speed_curve?: unknown[];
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
  max_seq_len?: number;
  kv_mode?: string;
  kv_label?: string;
  cpu_embed?: boolean;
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

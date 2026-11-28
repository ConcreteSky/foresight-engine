export interface TreeNode {
  node_id: string;
  rollout_id: string;
  step_idx: number;
  parent_id: string | null;
  branch_type: "golden_path" | "cutoff_trap" | "blind_spot" | "evaluated_path" | string;
  action_summary: string;
  p_pass: number;
  p_reg: number;
  q_hygiene: number;
  value_pre: number;
  value_post: number;
  sigma: number;
  call_graph_fan_in: number;
  source_diff_lines: number;
  test_diff_lines: number;
  ast_parse_ok: number;
  ruff_new_errors: number;
  gate_action: "COMMIT" | "VETO" | "FORK" | string;
  ground_truth_resolved: boolean;
  diff_excerpt: string;
}

export interface TrajectoryTree {
  instance_id: string;
  repo: string;
  base_commit: string;
  num_rollouts: number;
  max_steps: number;
  has_resolved_rollout: boolean;
  source_dataset: string;
  nodes: TreeNode[];
}

export interface TrajectoriesResponse {
  data_tier: string;
  count: number;
  trajectories: TrajectoryTree[];
}

export interface ReplayStep {
  step_idx: number;
  action: string;
  p_pass: number;
  p_reg: number;
  blast_radius: number;
  event: string;
}

export interface ReplayEntry {
  instance_id: string;
  repo: string;
  unsteered_steps: ReplayStep[];
  steered_steps: ReplayStep[];
  steps_saved: number;
  tokens_saved: number;
  unsteered_tokens: number;
  steered_tokens: number;
}

export interface ReplaysResponse {
  data_tier: string;
  count: number;
  replays: ReplayEntry[];
}

export interface PolicyBenchmarkSummary {
  policy: string;
  num_issues: number;
  clean_pass_rate: number;
  raw_pass_rate: number;
  regression_rate: number;
  mean_tokens_used: number;
  mean_steps: number;
  total_vetoes: number;
  total_forks: number;
  total_backtracks: number;
}

export interface BenchmarksResponse {
  data_tier: string;
  compute_env?: string;
  source_dataset?: string;
  dataset_stats?: {
    num_issues: number;
    num_trajectories: number;
    num_step_records: number;
    num_repos: number;
    repos: string[];
  };
  loro_calibration?: {
    overall_auroc: number;
    per_repo_auroc: Record<string, number>;
    delta_veto: number;
    sigma_fork: number;
    veto_precision: number;
    fork_rate: number;
    risk_coverage_curve: Array<{
      coverage: number;
      selective_risk: number;
      max_sigma: number;
    }>;
  };
  training_report?: {
    tabular_baseline?: {
      overall_auroc: number;
      overall_auroc_no_aux?: number;
    };
    neural_ensemble?: {
      status: string;
      overall_auroc?: number;
      overall_auroc_no_aux?: number;
    };
  };
  four_way_benchmark?: Record<string, PolicyBenchmarkSummary>;
  token_budget?: number;
}

export interface EvaluateRequestPayload {
  issue_description: string;
  repo_files: Record<string, string>;
  proposed_diff: string;
  updated_files?: Record<string, string | null>;
  prior_state?: {
    step_idx: number;
    total_steps: number;
    tokens_rem_frac: number;
    prev_exit_code: number;
    prev_test_pass_rate: number;
    prev_tests_ran: number;
    prog_score: number;
    thrash_ratio_prev: number;
    prev_v_post: number;
  };
  gating_cfg: {
    delta_veto: number;
    sigma_fork: number;
    token_budget: number;
    c_fork?: number;
  };
}

export interface EvaluateResponsePayload {
  model_source: string;
  decision: "COMMIT" | "VETO" | "FORK" | string;
  advantage: number;
  p_pass: number;
  p_reg: number;
  q_hygiene: number;
  c_rem: number;
  value_pre: number;
  sigma: number;
  member_values: number[];
  blast_radius: number;
  ast_parse_ok: number;
  cyclomatic_delta: number;
  source_diff_lines: number;
  test_diff_lines: number;
  unrelated_file_scatter: number;
  issue_symbol_cosine: number;
  touched_symbols: string[];
  impacted_files: string[];
  modified_files: string[];
  caller_edges: Array<{
    caller_file: string;
    target_file: string;
    symbol: string;
  }>;
  rationale: string;
  backtrack_preview: string | null;
}

export interface FetchPRDiffResponse {
  repo: string;
  pr_number: number;
  truncated: boolean;
  source_files: string[];
  test_files: string[];
  source_diff_lines: number;
  test_diff_lines: number;
  diff: string;
}

export async function evaluateEdit(
  payload: EvaluateRequestPayload
): Promise<EvaluateResponsePayload> {
  const res = await fetch("/api/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `Evaluation failed (${res.status})`);
  }
  return res.json();
}

export async function fetchPRDiff(prUrl: string): Promise<FetchPRDiffResponse> {
  const res = await fetch("/api/fetch-pr-diff", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pr_url: prUrl }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `PR fetch failed (${res.status})`);
  }
  return res.json();
}

export async function fetchTrajectories(): Promise<TrajectoriesResponse> {
  const res = await fetch("/api/trajectories");
  if (!res.ok) throw new Error(`Failed to fetch trajectories (${res.status})`);
  return res.json();
}

export async function fetchReplays(): Promise<ReplaysResponse> {
  const res = await fetch("/api/replays");
  if (!res.ok) throw new Error(`Failed to fetch replays (${res.status})`);
  return res.json();
}

export async function fetchBenchmarks(): Promise<BenchmarksResponse> {
  const res = await fetch("/api/benchmarks");
  if (!res.ok) throw new Error(`Failed to fetch benchmarks (${res.status})`);
  return res.json();
}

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

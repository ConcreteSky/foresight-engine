export interface TreeNode {
  node_id: string;
  rollout_id: string;
  step_idx: number;
  parent_id: string | null;
  branch_type: string;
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
  gate_action: string;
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
    base_failure_rate?: number;
    veto_recall_on_fail?: number;
    false_veto_rate_on_pass?: number;
    fork_rate: number;
    risk_coverage_curve: Array<{
      coverage: number;
      selective_risk: number;
      max_sigma: number;
    }>;
  };
  four_way_benchmark?: Record<string, PolicyBenchmarkSummary>;
  bootstrap_ci?: {
    n_resamples: number;
    seed: number;
    num_issues: number;
    policies: Record<
      string,
      {
        clean_pass_rate: number;
        clean_pass_ci95: [number, number];
        raw_pass_rate: number;
        raw_pass_ci95: [number, number];
        regression_rate: number;
        regression_ci95: [number, number];
        mean_steps?: number;
        mean_steps_ci95?: [number, number];
      }
    >;
    paired_deltas?: Record<
      string,
      {
        clean_pass: { delta: number; ci95: [number, number]; p_value: number };
        regression: { delta: number; ci95: [number, number]; p_value: number };
        mean_steps: { delta: number; ci95: [number, number]; p_value: number };
        mean_tokens?: { delta: number; ci95: [number, number]; p_value: number };
      }
    >;
  } | null;
  scaling_curve?: {
    seed: number;
    compute_env: string;
    points: Array<{
      scale_issues: number;
      num_trajectories: number;
      num_resolved_trajectories: number;
      num_steps: number;
      num_repos?: number;
      loro_auroc: number;
      veto_precision: number;
      ece: number;
    }>;
  } | null;
  token_budget?: number;
}

export interface EvaluateRequestPayload {
  issue_description: string;
  repo_files: Record<string, string>;
  proposed_diff: string;
  updated_files?: Record<string, string | null>;
  prior_state: {
    step_idx: number;
    total_steps: number;
    tokens_rem_frac: number;
    prev_exit_code: number;
    prev_test_pass_rate: number;
    prev_tests_ran: number;
    prog_score: number;
    thrash_ratio_prev: number;
    v_post_prev: number;
  };
  gating: {
    delta_veto: number;
    sigma_fork: number;
    token_budget: number;
  };
}

export interface EvaluateResponsePayload {
  decision: "COMMIT" | "VETO" | "FORK" | string;
  model_source: string;
  advantage: number;
  p_pass: number;
  p_reg: number;
  q_hygiene: number;
  c_rem: number;
  value_pre: number;
  sigma: number;
  member_values: number[];
  ast_parse_ok: number;
  call_graph_fan_in: number;
  cyclomatic_delta: number;
  source_diff_lines: number;
  test_diff_lines: number;
  unrelated_file_scatter: number;
  issue_symbol_cosine: number;
  touched_symbols: string[];
  impacted_files: string[];
  modified_files: string[];
  caller_edges: Array<{
    source: string;
    target: string;
    symbol: string;
  }>;
  reason: string;
  backtrack_preview: string | null;
}

export interface FetchPRDiffResponse {
  repo: string;
  pr_number: number;
  truncated: boolean;
  files: string[];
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

export interface RiskySymbolEntry {
  symbol: string;
  file: string;
  caller_count: number;
  callers: string[];
  complexity: number;
}

export interface IndexRepoResponse {
  files_indexed: number;
  top_risky_symbols: RiskySymbolEntry[];
  ast_summary: {
    parsed_files: number;
    total_defined_symbols: number;
    cross_file_edges: number;
  };
}

export interface LoadGitHubProjectResponse {
  repo: string;
  pr_number: number | null;
  files: Record<string, string>;
  diff: string;
  total_files_indexed: number;
  top_high_fan_in_symbols: Array<{ symbol: string; file: string; fan_in: number }>;
  top_risky_symbols?: RiskySymbolEntry[];
  ast_summary: {
    parsed_files: number;
    total_defined_symbols: number;
    cross_file_edges: number;
  };
}

export async function indexRepoFiles(
  repoFiles: Record<string, string>
): Promise<IndexRepoResponse> {
  const res = await fetch("/api/index-repo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_files: repoFiles }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `Repo indexing failed (${res.status})`);
  }
  return res.json();
}

export interface BranchTreeNode {
  node_id: string;
  branch_id: string;
  branch_label: string;
  eval_stage?: string;
  step_idx: number;
  parent_id: string | null;
  action_summary: string;
  rationale?: string;
  gate_action: string;
  branch_type: string;
  p_pass: number;
  p_reg: number;
  q_hygiene: number;
  value_pre: number;
  value_post: number;
  advantage?: number;
  sigma: number;
  member_values?: number[];
  v_retry: number | null;
  backtracked_to: string | null;
  call_graph_fan_in: number;
  cyclomatic_delta?: number;
  source_diff_lines: number;
  test_diff_lines: number;
  unrelated_file_scatter?: number;
  issue_symbol_cosine?: number;
  ast_parse_ok: number;
  touched_symbols?: string[];
  impacted_files: string[];
  modified_files?: string[];
  caller_edges?: Array<{ source: string; target: string; symbol: string }>;
  unified_diff?: string;
  reason: string;
  backtrack_summary: string | null;
}

export interface CandidateDiffPayload {
  id: string;
  label: string;
  proposed_diff: string;
  updated_files?: Record<string, string | null>;
}

export interface BranchForesightRequestPayload {
  issue_description: string;
  repo_files: Record<string, string>;
  proposed_diff: string;
  candidates?: CandidateDiffPayload[];
  gating: {
    delta_veto: number;
    sigma_fork: number;
    token_budget: number;
  };
  backtrack: {
    gamma_fail: number;
    delta_hyst: number;
    n_max: number;
  };
  custom_next_steps?: Array<{
    parent_node_id: string;
    action_summary: string;
    proposed_diff: string;
  }>;
}

export type BYOKProvider = "openai" | "gemini" | "groq" | "openrouter";

export interface GenerateBranchesRequestPayload {
  provider: BYOKProvider;
  api_key: string;
  model?: string;
  issue_description: string;
  repo_files: Record<string, string>;
  gating: {
    delta_veto: number;
    sigma_fork: number;
    token_budget: number;
  };
}

export interface BranchForesightResponsePayload {
  mode?: string;
  provider?: string | null;
  model?: string | null;
  model_source: string;
  eval_stage?: string;
  elapsed_ms: number;
  ast_parse_ok: number;
  call_graph_fan_in: number;
  touched_symbols: string[];
  impacted_files: string[];
  modified_files: string[];
  caller_edges: Array<{ source: string; target: string; symbol: string }>;
  branches?: BranchTreeNode[];
  tree_nodes: BranchTreeNode[];
  tree_edges: Array<{ source: string; target: string; kind: string }>;
  summary: {
    recommended_branch: string;
    recommended_node_id?: string;
    branch_count?: number;
    branch1_decision: string;
    branch2_decision: string;
    branch3_decision: string;
    branch_decisions?: Record<string, string>;
    commits?: number;
    vetoes: number;
    forks: number;
    backtracks: number;
    ast_callers_impacted: number;
    files_indexed: number;
  };
  backtrack_summaries: string[];
}

export async function generateLiveBranches(
  payload: GenerateBranchesRequestPayload
): Promise<BranchForesightResponsePayload> {
  const res = await fetch("/api/generate-branches", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `Live LLM branching failed (${res.status})`);
  }
  return res.json();
}

export async function loadGitHubProject(url: string): Promise<LoadGitHubProjectResponse> {
  const res = await fetch("/api/load-github-project", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `GitHub project load failed (${res.status})`);
  }
  return res.json();
}

export async function runBranchForesight(
  payload: BranchForesightRequestPayload
): Promise<BranchForesightResponsePayload> {
  const res = await fetch("/api/branch-foresight", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `Branch evaluation failed (${res.status})`);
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

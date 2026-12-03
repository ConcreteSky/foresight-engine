import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const MOCK_BRANCH = {
  model_source: "pure_python_loro_ensemble",
  elapsed_ms: 8.4,
  ast_parse_ok: 1,
  call_graph_fan_in: 3,
  touched_symbols: ["parse_record"],
  impacted_files: ["api/handler.py", "cli/main.py", "workers/batch.py"],
  modified_files: ["parser/records.py"],
  caller_edges: [
    { source: "api/handler.py", target: "parser/records.py", symbol: "parse_record" },
    { source: "cli/main.py", target: "parser/records.py", symbol: "parse_record" },
  ],
  tree_nodes: [
    {
      node_id: "s0",
      branch_id: "root",
      branch_label: "Base Checkpoint",
      step_idx: 0,
      parent_id: null,
      action_summary: "Indexed 4 .py files",
      gate_action: "BASE",
      branch_type: "root",
      p_pass: 0.25,
      p_reg: 0.08,
      q_hygiene: 0.95,
      value_pre: 0.4,
      value_post: 0.4,
      sigma: 0.01,
      v_retry: null,
      backtracked_to: null,
      call_graph_fan_in: 0,
      source_diff_lines: 0,
      test_diff_lines: 0,
      ast_parse_ok: 1,
      impacted_files: [],
      reason: "Base state",
      backtrack_summary: null,
    },
    {
      node_id: "b1_s1",
      branch_id: "branch_1",
      branch_label: "1. Your Proposed Edit",
      step_idx: 1,
      parent_id: "s0",
      action_summary: "Apply edit to parser/records.py",
      gate_action: "COMMIT",
      branch_type: "passing_path",
      p_pass: 0.72,
      p_reg: 0.06,
      q_hygiene: 0.91,
      value_pre: 0.62,
      value_post: 0.65,
      sigma: 0.015,
      v_retry: null,
      backtracked_to: null,
      call_graph_fan_in: 3,
      source_diff_lines: 2,
      test_diff_lines: 0,
      ast_parse_ok: 1,
      impacted_files: ["api/handler.py", "cli/main.py", "workers/batch.py"],
      reason: "Viable edit; committing directly.",
      backtrack_summary: null,
    },
  ],
  tree_edges: [{ source: "s0", target: "b1_s1", kind: "passing_path" }],
  summary: {
    recommended_branch: "2. Test-First Steered",
    branch1_decision: "COMMIT",
    branch2_decision: "COMMIT",
    branch3_decision: "VETO",
    vetoes: 1,
    forks: 0,
    backtracks: 1,
    estimated_tokens_saved: 6000,
    ast_callers_impacted: 3,
    files_indexed: 4,
  },
  backtrack_summaries: ["[Foresight Backtrack Summary] Rolled back drift trap."],
};

const MOCK_TRAJECTORIES = {
  data_tier: "production",
  count: 1,
  trajectories: [
    {
      instance_id: "django__django-10001",
      repo: "django/django",
      base_commit: "abc1234",
      num_rollouts: 2,
      max_steps: 2,
      has_resolved_rollout: true,
      source_dataset: "nebius/SWE-agent-trajectories",
      nodes: [
        {
          node_id: "r1__s0",
          rollout_id: "r1",
          step_idx: 0,
          parent_id: null,
          branch_type: "passing_path",
          action_summary: "Fix queryset filter edge case",
          p_pass: 0.84,
          p_reg: 0.06,
          q_hygiene: 0.92,
          value_pre: 0.79,
          value_post: 0.82,
          sigma: 0.04,
          call_graph_fan_in: 4,
          source_diff_lines: 8,
          test_diff_lines: 14,
          ast_parse_ok: 1,
          ruff_new_errors: 0,
          gate_action: "COMMIT",
          ground_truth_resolved: true,
          diff_excerpt: "+if value is None: return qs",
        },
      ],
    },
  ],
};

const MOCK_REPLAYS = {
  data_tier: "production",
  count: 1,
  replays: [
    {
      instance_id: "django__django-10001",
      repo: "django/django",
      unsteered_steps: [
        { step_idx: 0, action: "Bloated edit", p_pass: 0.2, p_reg: 0.6, blast_radius: 18, event: "drift" },
      ],
      steered_steps: [
        { step_idx: 0, action: "Targeted fix", p_pass: 0.84, p_reg: 0.06, blast_radius: 4, event: "commit" },
      ],
      steps_saved: 3,
      tokens_saved: 4200,
      unsteered_tokens: 9800,
      steered_tokens: 5600,
    },
  ],
};

const MOCK_BENCHMARKS = {
  data_tier: "production",
  compute_env: "local_cpu",
  source_dataset: "nebius/SWE-agent-trajectories",
  dataset_stats: {
    num_issues: 350,
    num_trajectories: 2027,
    num_step_records: 43943,
    num_repos: 250,
    repos: ["django/django"],
  },
  loro_calibration: {
    overall_auroc: 0.7378,
    per_repo_auroc: { fold_1: 0.8515 },
    delta_veto: 0.05048,
    sigma_fork: 0.01154,
    veto_precision: 1.0,
    false_veto_rate_on_pass: 0.0,
    fork_rate: 0.1499,
    risk_coverage_curve: [
      { coverage: 0.5, selective_risk: 0.0216, max_sigma: 0.0087 },
      { coverage: 1.0, selective_risk: 0.0676, max_sigma: 0.2838 },
    ],
  },
  four_way_benchmark: {
    foresight_tree_search: {
      policy: "foresight_tree_search",
      num_issues: 350,
      clean_pass_rate: 0.1286,
      raw_pass_rate: 0.1286,
      regression_rate: 0.0314,
      mean_tokens_used: 36954,
      mean_steps: 19.14,
      total_vetoes: 577,
      total_forks: 552,
      total_backtracks: 448,
    },
  },
  token_budget: 40000,
};

describe("Foresight Engine Real Branching Product UI", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/api/branch-foresight")) {
          return { ok: true, json: async () => MOCK_BRANCH };
        }
        if (url.includes("/api/trajectories")) {
          return { ok: true, json: async () => MOCK_TRAJECTORIES };
        }
        if (url.includes("/api/replays")) {
          return { ok: true, json: async () => MOCK_REPLAYS };
        }
        return { ok: true, json: async () => MOCK_BENCHMARKS };
      })
    );
  });

  it("shows OnboardingIntro, first-run bar, X-Ray, and executes explicit Run Foresight branching", async () => {
    render(<App />);
    fireEvent.click(screen.getByText("Continue to Engine →"));

    // Quiet dismissible first-run bar + Blast-Radius X-Ray + Plain-English Gating Modes
    expect(screen.getByTestId("first-run-bar")).toBeInTheDocument();
    expect(screen.getByTestId("blast-radius-xray")).toBeInTheDocument();
    expect(screen.getByText("Strict")).toBeInTheDocument();
    expect(screen.getByText("Calibrated")).toBeInTheDocument();
    expect(screen.getByText("Permissive")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("Dismiss quick start tip"));
    expect(screen.queryByTestId("first-run-bar")).not.toBeInTheDocument();

    // Must NOT auto-run silently before user clicks Run Foresight
    expect(screen.queryByTestId("run-delta-bar")).not.toBeInTheDocument();

    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);
    await waitFor(() => {
      expect(screen.getByTestId("run-delta-bar")).toBeInTheDocument();
    });
    expect(screen.getByLabelText("Live Multi-Branch Foresight Tree")).toBeInTheDocument();
    expect(screen.getByLabelText("Live Interactive AST Call Graph")).toBeInTheDocument();
    expect(screen.getByText("Copy GitHub PR Check")).toBeInTheDocument();
    expect(screen.getByTestId("branch-node-b1_s1")).toBeInTheDocument();
  });

  it("navigates across Agent Replays and Benchmarks views", async () => {
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    render(<App />);

    fireEvent.click(screen.getByText("Agent Replays"));
    await waitFor(() => {
      expect(screen.getByText("django__django-10001")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("Benchmarks"));
    expect(screen.getByText("0.7378")).toBeInTheDocument();
  });

  it("reads calibrated thresholds from /api/benchmarks and sends them in Run Foresight", async () => {
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    const customBenchmarks = {
      ...MOCK_BENCHMARKS,
      loro_calibration: {
        ...MOCK_BENCHMARKS.loro_calibration,
        delta_veto: 0.0777,
        sigma_fork: 0.0222,
      },
    };
    const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
      if (url.includes("/api/branch-foresight")) {
        return { ok: true, json: async () => MOCK_BRANCH };
      }
      if (url.includes("/api/trajectories")) {
        return { ok: true, json: async () => MOCK_TRAJECTORIES };
      }
      if (url.includes("/api/replays")) {
        return { ok: true, json: async () => MOCK_REPLAYS };
      }
      return { ok: true, json: async () => customBenchmarks };
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/δ=0\.0777, σ=0\.0222/)).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);
    await waitFor(() => {
      expect(screen.getByTestId("run-delta-bar")).toBeInTheDocument();
    });

    const branchCall = fetchMock.mock.calls.find(([url]) =>
      String(url).includes("/api/branch-foresight")
    );
    expect(branchCall).toBeDefined();
    const sentPayload = JSON.parse(String(branchCall![1]?.body));
    expect(sentPayload.gating.delta_veto).toBe(0.0777);
    expect(sentPayload.gating.sigma_fork).toBe(0.0222);
  });
});

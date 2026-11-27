import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const MOCK_TRAJECTORIES = {
  data_tier: "local_smoke",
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
          branch_type: "golden_path",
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
        {
          node_id: "r2__s0",
          rollout_id: "r2",
          step_idx: 0,
          parent_id: null,
          branch_type: "cutoff_trap",
          action_summary: "Rewrite entire query compiler",
          p_pass: 0.18,
          p_reg: 0.68,
          q_hygiene: 0.25,
          value_pre: -0.2,
          value_post: -0.3,
          sigma: 0.05,
          call_graph_fan_in: 22,
          source_diff_lines: 210,
          test_diff_lines: 0,
          ast_parse_ok: 1,
          ruff_new_errors: 3,
          gate_action: "VETO",
          ground_truth_resolved: false,
          diff_excerpt: "+# massive rewrite",
        },
      ],
    },
  ],
};

const MOCK_REPLAYS = {
  data_tier: "local_smoke",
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
  data_tier: "local_smoke",
  compute_env: "local_cpu",
  source_dataset: "nebius/SWE-agent-trajectories",
  dataset_stats: {
    num_issues: 6,
    num_trajectories: 18,
    num_step_records: 120,
    num_repos: 3,
    repos: ["django/django", "sympy/sympy", "pytest-dev/pytest"],
  },
  loro_calibration: {
    overall_auroc: 0.76,
    per_repo_auroc: { "django/django": 0.78 },
    delta_veto: 0.09,
    sigma_fork: 0.11,
    veto_precision: 0.81,
    fork_rate: 0.12,
    risk_coverage_curve: [
      { coverage: 0.5, selective_risk: 0.14, max_sigma: 0.06 },
      { coverage: 1.0, selective_risk: 0.24, max_sigma: 0.15 },
    ],
  },
  four_way_benchmark: {
    strong_heuristic: {
      policy: "strong_heuristic",
      num_issues: 6,
      clean_pass_rate: 0.5,
      raw_pass_rate: 0.5,
      regression_rate: 0.17,
      mean_tokens_used: 18000,
      mean_steps: 10,
      total_vetoes: 2,
      total_forks: 0,
      total_backtracks: 1,
    },
    foresight_tree_search: {
      policy: "foresight_tree_search",
      num_issues: 6,
      clean_pass_rate: 0.67,
      raw_pass_rate: 0.67,
      regression_rate: 0.0,
      mean_tokens_used: 14500,
      mean_steps: 8,
      total_vetoes: 3,
      total_forks: 1,
      total_backtracks: 1,
    },
  },
  token_budget: 40000,
};

describe("Foresight Horizon Web Lab", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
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

  it("renders Foresight Horizon tree and updates NodeInspector on node click", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("django__django-10001")).toBeInTheDocument();
    });
    expect(screen.getByText("84.0%")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("tree-node-r2__s0"));
    expect(screen.getByText("18.0%")).toBeInTheDocument();
    expect(screen.getByText("22 callers")).toBeInTheDocument();
    expect(screen.getByText("UNRESOLVED")).toBeInTheDocument();
  });

  it("switches to Replay and Benchmarks tabs and renders real metrics", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("django__django-10001")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("2. Unsteered vs. Foresight"));
    expect(screen.getByText(/Tokens saved: 4,200/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText(/3\. Science & Benchmarks/i));
    expect(screen.getByText("0.7600")).toBeInTheDocument();
    expect(screen.getByText("Foresight Tree Search (Full)")).toBeInTheDocument();
  });
});

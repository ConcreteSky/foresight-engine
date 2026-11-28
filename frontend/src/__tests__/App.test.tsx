import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const MOCK_EVAL = {
  decision: "COMMIT",
  model_source: "pure_python_loro_ensemble",
  advantage: 0.06,
  p_pass: 0.74,
  p_reg: 0.05,
  q_hygiene: 0.91,
  c_rem: 4200,
  value_pre: 0.34,
  sigma: 0.012,
  member_values: [0.33, 0.35, 0.34, 0.32, 0.36],
  ast_parse_ok: 1,
  call_graph_fan_in: 1,
  cyclomatic_delta: 1,
  source_diff_lines: 2,
  test_diff_lines: 3,
  unrelated_file_scatter: 0.0,
  issue_symbol_cosine: 0.62,
  touched_symbols: ["safe_div"],
  impacted_files: ["service.py"],
  modified_files: ["math_ops.py"],
  caller_edges: [{ source: "service.py", target: "math_ops.py", symbol: "safe_div" }],
  reason: "Viable edit (dV=+0.060, sigma=0.012); committing directly.",
  backtrack_preview: null,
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
    delta_veto: 0.1032,
    sigma_fork: 0.0253,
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

describe("Foresight Engine Are.na Monochrome UI", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/api/evaluate")) {
          return { ok: true, json: async () => MOCK_EVAL };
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

  it("shows OnboardingIntro on first visit and enters Try It Live sandbox on CTA click", async () => {
    render(<App />);
    expect(screen.getByText("01 · INSPECT")).toBeInTheDocument();
    expect(screen.getByText("Continue to Engine →")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Continue to Engine →"));

    await waitFor(() => {
      expect(screen.getByTestId("live-decision-banner")).toBeInTheDocument();
    });
    expect(screen.getByText("Real 5-Model PRM · live ast.parse()")).toBeInTheDocument();
    expect(screen.getByLabelText("Live AST Call-Graph Blast Radius")).toBeInTheDocument();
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
    expect(screen.getByText("Foresight Tree Search (Full)")).toBeInTheDocument();
  });
});

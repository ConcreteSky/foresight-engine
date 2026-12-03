// @ts-expect-error -- @types/node is not in frontend devDependencies; Vitest provides Node builtins at runtime
import fs from "node:fs";
// @ts-expect-error -- @types/node is not in frontend devDependencies; Vitest provides Node builtins at runtime
import path from "node:path";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type { BranchForesightResponsePayload, BranchTreeNode } from "../api/client";
import { DetailsPanel } from "../components/DetailsPanel";
import { VerdictBox } from "../components/VerdictBox";

declare const __dirname: string;

const SAMPLE_PARSE_RECORD_FILES: Record<string, string> = {
  "parser/records.py": "def parse_record(raw: str) -> dict:\n    return {'id': raw.strip()}\n",
  "api/handler.py":
    "from parser.records import parse_record\n\ndef handle(payload):\n    return parse_record(payload)\n",
  "cli/main.py":
    "from parser.records import parse_record\n\ndef run_cli(arg):\n    return parse_record(arg)\n",
};

const SAMPLE_PARSE_RECORD_DIFF = [
  "diff --git a/parser/records.py b/parser/records.py",
  "--- a/parser/records.py",
  "+++ b/parser/records.py",
  "@@ -1,2 +1,4 @@",
  " def parse_record(raw: str) -> dict:",
  "+    if not raw:",
  "+        return {}",
  "     return {'id': raw.strip()}",
].join("\n");

const MOCK_GITHUB_PROJECT_WITH_DIFF = {
  repo: "owner/repo",
  pr_number: 12,
  files: SAMPLE_PARSE_RECORD_FILES,
  diff: SAMPLE_PARSE_RECORD_DIFF,
  total_files_indexed: 3,
  top_high_fan_in_symbols: [{ symbol: "parse_record", file: "parser/records.py", fan_in: 2 }],
  top_risky_symbols: [
    {
      symbol: "parse_record",
      file: "parser/records.py",
      caller_count: 2,
      callers: ["api/handler.py", "cli/main.py"],
      complexity: 2,
    },
  ],
  ast_summary: {
    parsed_files: 3,
    total_defined_symbols: 3,
    cross_file_edges: 2,
  },
};

const MOCK_GITHUB_PROJECT_NO_DIFF = {
  ...MOCK_GITHUB_PROJECT_WITH_DIFF,
  pr_number: null,
  diff: "",
};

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
  count: 2,
  trajectories: [
    {
      instance_id: "django__django-10001",
      repo: "django/django",
      base_commit: "abc1234",
      num_rollouts: 2,
      max_steps: 3,
      has_resolved_rollout: false,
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
          sigma: 0.004,
          call_graph_fan_in: 4,
          source_diff_lines: 8,
          test_diff_lines: 14,
          ast_parse_ok: 1,
          ruff_new_errors: 0,
          gate_action: "COMMIT",
          ground_truth_resolved: false,
          explanation: ["Committed step should not appear in What Foresight did."],
          diff_excerpt: "+if value is None: return qs",
        },
        {
          node_id: "r1__s1",
          rollout_id: "r1",
          step_idx: 1,
          parent_id: "r1__s0",
          branch_type: "cutoff_trap",
          action_summary: "Modify shared migration loader",
          p_pass: 0.18,
          p_reg: 0.72,
          q_hygiene: 0.3,
          value_pre: 0.22,
          value_post: 0.14,
          sigma: 0.009,
          call_graph_fan_in: 12,
          source_diff_lines: 42,
          test_diff_lines: 0,
          ast_parse_ok: 1,
          ruff_new_errors: 0,
          gate_action: "VETO",
          ground_truth_resolved: false,
          explanation: ["Large unverified edit touches 12 caller files with no tests."],
          diff_excerpt: "--- a/django/db/migrations/loader.py\n+++ b/django/db/migrations/loader.py\n@@ -10 +10 @@\n+raise RuntimeError('blocked')",
        },
        {
          node_id: "r1__s2",
          rollout_id: "r1",
          step_idx: 2,
          parent_id: "r1__s1",
          branch_type: "blind_spot",
          action_summary: "Explore alternative queryset annotation",
          p_pass: 0.45,
          p_reg: 0.28,
          q_hygiene: 0.7,
          value_pre: 0.52,
          value_post: 0.5,
          sigma: 0.031,
          call_graph_fan_in: 3,
          source_diff_lines: 10,
          test_diff_lines: 2,
          ast_parse_ok: 1,
          ruff_new_errors: 0,
          gate_action: "FORK",
          ground_truth_resolved: false,
          explanation: ["Ensemble uncertainty exceeds fork threshold; exploring alternative."],
          diff_excerpt: "--- a/django/db/models/query.py\n+++ b/django/db/models/query.py\n@@ -5 +5 @@\n+return qs.distinct()",
        },
      ],
    },
    {
      instance_id: "sympy__sympy-20002",
      repo: "sympy/sympy",
      base_commit: "def5678",
      num_rollouts: 1,
      max_steps: 1,
      has_resolved_rollout: true,
      source_dataset: "nebius/SWE-agent-trajectories",
      nodes: [
        {
          node_id: "r2__s0",
          rollout_id: "r2",
          step_idx: 0,
          parent_id: null,
          branch_type: "passing_path",
          action_summary: "Tighten Matrix.rank check",
          p_pass: 0.9,
          p_reg: 0.04,
          q_hygiene: 0.95,
          value_pre: 0.88,
          value_post: 0.9,
          sigma: 0.003,
          call_graph_fan_in: 2,
          source_diff_lines: 4,
          test_diff_lines: 6,
          ast_parse_ok: 1,
          ruff_new_errors: 0,
          gate_action: "COMMIT",
          ground_truth_resolved: true,
          explanation: ["Clean surgical fix."],
          diff_excerpt: "+if self.is_zero_matrix: return 0",
        },
      ],
    },
  ],
};

const MOCK_REPLAYS = {
  data_tier: "production",
  count: 2,
  replays: [
    {
      instance_id: "django__django-10001",
      repo: "django/django",
      unsteered_steps: [
        { step_idx: 0, action: "Bloated edit", p_pass: 0.2, p_reg: 0.6, blast_radius: 18, event: "drift" },
        { step_idx: 1, action: "Retry edit", p_pass: 0.25, p_reg: 0.55, blast_radius: 12, event: "drift" },
      ],
      steered_steps: [
        { step_idx: 0, action: "Targeted fix", p_pass: 0.84, p_reg: 0.06, blast_radius: 4, event: "commit" },
      ],
      steps_saved: 3,
      tokens_saved: 4200,
      unsteered_tokens: 9800,
      steered_tokens: 5600,
    },
    {
      instance_id: "sympy__sympy-20002",
      repo: "sympy/sympy",
      unsteered_steps: [
        { step_idx: 0, action: "Direct fix", p_pass: 0.9, p_reg: 0.04, blast_radius: 2, event: "commit" },
      ],
      steered_steps: [
        { step_idx: 0, action: "Direct fix", p_pass: 0.9, p_reg: 0.04, blast_radius: 2, event: "commit" },
      ],
      steps_saved: 0,
      tokens_saved: 0,
      unsteered_tokens: 3100,
      steered_tokens: 3100,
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

function stubDefaultFetch(
  overrides?: (url: string, init?: RequestInit) => Promise<unknown> | unknown
) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (overrides) {
      const custom = await overrides(url, init);
      if (custom !== undefined) return custom;
    }
    if (url.includes("/api/load-github-project")) {
      return { ok: true, json: async () => MOCK_GITHUB_PROJECT_WITH_DIFF };
    }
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
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

async function loadCodeViaGitHub(url = "https://github.com/owner/repo/pull/12") {
  fireEvent.change(screen.getByLabelText("Public GitHub repository or PR URL"), {
    target: { value: url },
  });
  fireEvent.click(screen.getByRole("button", { name: "Load" }));
  await waitFor(() => {
    expect(screen.getByLabelText("Step 2: Add the change")).toBeInTheDocument();
  });
}

function buildBranchPayload(
  decision: "COMMIT" | "VETO" | "FORK",
  explanation: string[]
): BranchForesightResponsePayload {
  const base = structuredClone(MOCK_BRANCH) as BranchForesightResponsePayload;
  base.tree_nodes[1].gate_action = decision;
  base.tree_nodes[1].explanation = explanation;
  base.summary.branch1_decision = decision;
  base.verdict = {
    decision,
    explanation,
    node_id: "b1_s1",
    branch_label: "1. Your Proposed Edit",
  };
  return base;
}

describe("Foresight Engine Try It Live Redesign", () => {
  let fetchMock: ReturnType<typeof stubDefaultFetch>;

  beforeEach(() => {
    window.sessionStorage.clear();
    fetchMock = stubDefaultFetch();
  });

  it("shows OnboardingIntro then starts with a clean empty state (no prefilled code/diff, no Try Example, no results)", async () => {
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
    fireEvent.click(screen.getByText("Continue to Engine →"));

    // No prefilled values, no Try Example (handwritten), no results/X-Ray/Step 2 on load
    const urlInput = screen.getByLabelText("Public GitHub repository or PR URL") as HTMLInputElement;
    expect(urlInput.value).toBe("");
    expect(screen.getByRole("button", { name: "Example case" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Try Example/i })).not.toBeInTheDocument();
    expect(screen.queryByTestId("blast-radius-xray")).not.toBeInTheDocument();
    expect(screen.queryByTestId("verdict-box")).not.toBeInTheDocument();
    expect(screen.queryByTestId("run-delta-bar")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Live Multi-Branch Foresight Tree")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Selected Branch Inspector")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Step 2: Add the change")).not.toBeInTheDocument();
    expect(document.getElementById("diff-editor")).toBeNull();
    expect(document.getElementById("issue-input")).toBeNull();
  });

  it("advances step-indicator from Step 1 to Step 2 on code load without diff, then Step 3 when diff is added", async () => {
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/load-github-project")) {
        return { ok: true, json: async () => MOCK_GITHUB_PROJECT_NO_DIFF };
      }
      return undefined;
    });

    render(<App />);

    const stepIndicator = screen.getByTestId("step-indicator");
    const step1 = within(stepIndicator).getByText("1 Load code").closest("div")!;
    const step2 = within(stepIndicator).getByText("2 Add the change").closest("div")!;
    const step3 = within(stepIndicator).getByText("3 Run").closest("div")!;

    expect(step1).toHaveAttribute("data-active", "true");
    expect(step2).toHaveAttribute("data-active", "false");
    expect(step3).toHaveAttribute("data-active", "false");

    await loadCodeViaGitHub("https://github.com/owner/repo");

    expect(step1).toHaveAttribute("data-active", "false");
    expect(step2).toHaveAttribute("data-active", "true");
    expect(step3).toHaveAttribute("data-active", "false");

    const diffEditor = document.getElementById("diff-editor") as HTMLTextAreaElement;
    fireEvent.change(diffEditor, { target: { value: SAMPLE_PARSE_RECORD_DIFF } });

    expect(step1).toHaveAttribute("data-active", "false");
    expect(step2).toHaveAttribute("data-active", "false");
    expect(step3).toHaveAttribute("data-active", "true");
  });

  it("shows Advanced section open by default to reveal BYOK, extra patches, and gating sensitivity", async () => {
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

    const advanced = screen.getByTestId("advanced-panel");
    expect(advanced.tagName).toBe("SECTION");
    expect(advanced).toBeVisible();
    expect(within(advanced).getByRole("heading", { name: "Advanced" })).toBeInTheDocument();

    expect(within(advanced).getByRole("button", { name: "Live LLM (BYOK)" })).toBeInTheDocument();
    expect(within(advanced).getByText(/Compare extra patches/)).toBeInTheDocument();
    expect(within(advanced).getByRole("button", { name: "+ Patch B" })).toBeInTheDocument();
    expect(within(advanced).getByRole("group", { name: "Gating sensitivity mode" })).toBeInTheDocument();
    expect(within(advanced).getByText("Strict")).toBeInTheDocument();
    expect(within(advanced).getByText("Calibrated")).toBeInTheDocument();
    expect(within(advanced).getByText("Permissive")).toBeInTheDocument();
  });

  it("disables Run button with clear reason until code and diff exist, then executes Run Foresight", async () => {
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/load-github-project")) {
        return { ok: true, json: async () => MOCK_GITHUB_PROJECT_NO_DIFF };
      }
      return undefined;
    });

    render(<App />);

    const runBtn = screen.getByRole("button", { name: /Run Foresight/ });
    expect(runBtn).toBeDisabled();
    expect(screen.getByText("Load code in Step 1 first.")).toBeInTheDocument();

    await loadCodeViaGitHub("https://github.com/owner/repo");

    expect(runBtn).toBeDisabled();
    expect(screen.getByText("Paste a diff in Step 2 to run.")).toBeInTheDocument();
    expect(screen.getByTestId("blast-radius-xray")).toBeInTheDocument();

    const diffEditor = document.getElementById("diff-editor") as HTMLTextAreaElement;
    fireEvent.change(diffEditor, { target: { value: SAMPLE_PARSE_RECORD_DIFF } });

    expect(runBtn).not.toBeDisabled();
    expect(screen.queryByText("Load code in Step 1 first.")).not.toBeInTheDocument();
    expect(screen.queryByText("Paste a diff in Step 2 to run.")).not.toBeInTheDocument();

    fireEvent.click(runBtn);
    await waitFor(() => {
      expect(screen.getByTestId("verdict-box")).toBeInTheDocument();
    });
    expect(screen.getByTestId("run-delta-bar")).toBeInTheDocument();
    expect(screen.getByLabelText("Live Multi-Branch Foresight Tree")).toBeInTheDocument();
    expect(screen.getByLabelText("Live Interactive AST Call Graph")).toBeInTheDocument();
    expect(screen.getByText("Copy GitHub PR Check")).toBeInTheDocument();
    expect(screen.getByTestId("branch-node-b1_s1")).toBeInTheDocument();
  });
});

describe("VerdictBox & DetailsPanel", () => {
  it("renders COMMIT decision with server explanation text", () => {
    const payload = buildBranchPayload("COMMIT", [
      "All impacted callers remain compatible.",
      "Added targeted regression tests.",
    ]);
    render(<VerdictBox result={payload} />);

    expect(screen.getByTestId("verdict-decision")).toHaveTextContent("COMMIT");
    expect(screen.getByText("Safe to proceed")).toBeInTheDocument();
    expect(screen.getByText("All impacted callers remain compatible.")).toBeInTheDocument();
    expect(screen.getByText("Added targeted regression tests.")).toBeInTheDocument();
  });

  it("renders VETO decision with server explanation text", () => {
    const payload = buildBranchPayload("VETO", [
      "Value dropped below calibrated veto threshold.",
    ]);
    render(<VerdictBox result={payload} />);

    expect(screen.getByTestId("verdict-decision")).toHaveTextContent("VETO");
    expect(screen.getByText("Blocked — risky change detected")).toBeInTheDocument();
    expect(screen.getByText("Value dropped below calibrated veto threshold.")).toBeInTheDocument();
  });

  it("renders FORK decision with server explanation and fallback text when empty", () => {
    const withReason = buildBranchPayload("FORK", [
      "Ensemble disagreement exceeds fork threshold.",
    ]);
    const { rerender } = render(<VerdictBox result={withReason} />);

    expect(screen.getByTestId("verdict-decision")).toHaveTextContent("FORK");
    expect(screen.getByText("Uncertain — review or compare alternatives")).toBeInTheDocument();
    expect(screen.getByText("Ensemble disagreement exceeds fork threshold.")).toBeInTheDocument();

    const emptyExplanation = buildBranchPayload("FORK", []);
    rerender(<VerdictBox result={emptyExplanation} />);
    expect(screen.getByTestId("verdict-decision")).toHaveTextContent("FORK");
    expect(
      screen.getByText("No specific risk signal; the decision comes from the overall model score.")
    ).toBeInTheDocument();
  });

  it("keeps DetailsPanel collapsed by default and expands to show raw numbers with tooltips", () => {
    const node = MOCK_BRANCH.tree_nodes[1] as BranchTreeNode;
    render(
      <DetailsPanel node={node} deltaVeto={0.05048} sigmaFork={0.01154} tokenBudget={40000} />
    );

    const details = screen.getByTestId("details-panel") as HTMLDetailsElement;
    expect(details.open).toBe(false);

    fireEvent.click(screen.getByText("Details"));
    expect(details.open).toBe(true);

    const expectedMetrics = [
      {
        label: "Test pass chance (p_pass)",
        value: "72.0%",
        tooltip: "Estimated probability that this change passes tests without failing existing checks.",
      },
      {
        label: "Regression risk (p_reg)",
        value: "6.0%",
        tooltip: "Estimated probability that this change introduces a regression or breaks callers.",
      },
      {
        label: "Model uncertainty (σ)",
        value: "0.0150",
        tooltip: "Ensemble disagreement across the 5 scoring models.",
      },
      {
        label: "State score V(s)",
        value: "0.6200",
        tooltip: "Overall state value V(s) combining pass chance, regression risk, and edit hygiene.",
      },
      {
        label: "Veto threshold (δ_veto)",
        value: "0.0505",
        tooltip: "Maximum allowed value drop before Foresight blocks an edit with VETO.",
      },
      {
        label: "Fork threshold (σ_fork)",
        value: "0.0115",
        tooltip: "Maximum allowed model disagreement before Foresight flags FORK for review.",
      },
    ];

    for (const metric of expectedMetrics) {
      const labelEl = screen.getByText(metric.label);
      const cell = labelEl.closest(".metric-cell");
      expect(cell).not.toBeNull();
      expect(cell).toHaveAttribute("title", metric.tooltip);
      expect(within(cell as HTMLElement).getByText(metric.value)).toBeInTheDocument();
    }
  });
});

describe("Tab State, Loading, Calibrated Thresholds & Error Handling", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    stubDefaultFetch();
  });

  it("preserves Try It Live run and verdict box across Benchmarks tab switch", async () => {
    render(<App />);
    await loadCodeViaGitHub();

    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));
    await waitFor(() => {
      expect(screen.getByTestId("verdict-box")).toBeInTheDocument();
    });
    expect(screen.getByTestId("run-delta-bar")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Benchmarks/ }));
    expect(screen.getByText("0.7378")).toBeInTheDocument();
    expect(screen.getByTestId("verdict-box")).not.toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: /Try It Live/ }));
    expect(screen.getByTestId("verdict-box")).toBeVisible();
    expect(screen.getByTestId("run-delta-bar")).toBeVisible();
  });

  it("disables Run Foresight button while fetch request is in flight", async () => {
    let resolveBranch!: (value: unknown) => void;
    const pendingBranch = new Promise((resolve) => {
      resolveBranch = resolve;
    });
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/branch-foresight")) {
        return pendingBranch;
      }
      return undefined;
    });

    render(<App />);
    await loadCodeViaGitHub();

    const runBtn = screen.getByRole("button", { name: /Run Foresight/ });
    expect(runBtn).not.toBeDisabled();

    fireEvent.click(runBtn);
    await waitFor(() => {
      expect(runBtn).toBeDisabled();
    });

    resolveBranch({ ok: true, json: async () => MOCK_BRANCH });
    await waitFor(() => {
      expect(screen.getByTestId("verdict-box")).toBeInTheDocument();
    });
    expect(runBtn).not.toBeDisabled();
  });

  it("reads calibrated thresholds from /api/benchmarks and sends them in Run Foresight", async () => {
    const customBenchmarks = {
      ...MOCK_BENCHMARKS,
      loro_calibration: {
        ...MOCK_BENCHMARKS.loro_calibration,
        delta_veto: 0.0777,
        sigma_fork: 0.0222,
      },
    };
    const fetchMock = stubDefaultFetch(async (url) => {
      if (url.includes("/api/benchmarks")) {
        return { ok: true, json: async () => customBenchmarks };
      }
      return undefined;
    });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/δ=0\.0777, σ=0\.0222/)).toBeInTheDocument();
    });

    await loadCodeViaGitHub();
    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));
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

  it("shows clear prompt when loading an empty GitHub URL", async () => {
    const fetchMock = stubDefaultFetch();
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

    fireEvent.click(screen.getByRole("button", { name: "Load" }));
    expect(screen.getByTestId("github-error")).toHaveTextContent(
      "Enter a GitHub repository or pull request URL"
    );
    expect(
      fetchMock.mock.calls.some(([url]) => String(url).includes("/api/load-github-project"))
    ).toBe(false);
  });

  it("rejects non-GitHub URLs with a clear message", async () => {
    const fetchMock = stubDefaultFetch();
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

    fireEvent.change(screen.getByLabelText("Public GitHub repository or PR URL"), {
      target: { value: "https://gitlab.com/example/project" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Load" }));

    expect(screen.getByTestId("github-error")).toHaveTextContent(
      "Only public github.com repository or pull request URLs are supported."
    );
    expect(
      fetchMock.mock.calls.some(([url]) => String(url).includes("/api/load-github-project"))
    ).toBe(false);
  });

  it("shows rate-limit recovery message on GitHub 403/429 responses", async () => {
    let statusCode = 403;
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/load-github-project")) {
        return {
          ok: false,
          status: statusCode,
          json: async () => ({ detail: "API rate limit exceeded" }),
        };
      }
      return undefined;
    });
    render(<App />);

    fireEvent.change(screen.getByLabelText("Public GitHub repository or PR URL"), {
      target: { value: "https://github.com/owner/repo/pull/12" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Load" }));

    await waitFor(() => {
      expect(screen.getByTestId("github-error")).toHaveTextContent(
        "GitHub API rate limit reached. Wait a few minutes or paste a diff directly below."
      );
    });

    statusCode = 429;
    fireEvent.click(screen.getByRole("button", { name: "Load" }));
    await waitFor(() => {
      expect(screen.getByTestId("github-error")).toHaveTextContent(
        "GitHub API rate limit reached. Wait a few minutes or paste a diff directly below."
      );
    });
  });

  it("shows not-found recovery message on GitHub 404 response", async () => {
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/load-github-project")) {
        return { ok: false, status: 404, json: async () => ({ detail: "Not found" }) };
      }
      return undefined;
    });
    render(<App />);

    fireEvent.change(screen.getByLabelText("Public GitHub repository or PR URL"), {
      target: { value: "https://github.com/owner/private-repo" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Load" }));

    await waitFor(() => {
      expect(screen.getByTestId("github-error")).toHaveTextContent(
        "Repository or pull request not found (it may be private or deleted)."
      );
    });
  });

  it("shows 400 KB limit message on 413 payload-too-large error", async () => {
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/branch-foresight")) {
        return { ok: false, status: 413, json: async () => ({ detail: "Payload too large" }) };
      }
      return undefined;
    });
    render(<App />);
    await loadCodeViaGitHub();

    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));
    await waitFor(() => {
      expect(screen.getByTestId("run-error")).toHaveTextContent(
        "Diff or repository payload is too large (400 KB limit)."
      );
    });
  });

  it("shows Python-only message when diff contains no .py files", async () => {
    render(<App />);
    await loadCodeViaGitHub();

    const diffEditor = document.getElementById("diff-editor") as HTMLTextAreaElement;
    fireEvent.change(diffEditor, {
      target: {
        value: [
          "diff --git a/README.md b/README.md",
          "--- a/README.md",
          "+++ b/README.md",
          "@@ -1 +1 @@",
          "-old",
          "+new",
        ].join("\n"),
      },
    });
    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));

    expect(screen.getByTestId("run-error")).toHaveTextContent(
      "No Python (.py) files were found in this diff. Foresight currently analyzes Python code changes."
    );
  });

  it("shows unified diff format guidance when diff is malformed", async () => {
    render(<App />);
    await loadCodeViaGitHub();

    const diffEditor = document.getElementById("diff-editor") as HTMLTextAreaElement;
    fireEvent.change(diffEditor, { target: { value: "this is not a unified diff" } });
    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));

    expect(screen.getByTestId("run-error")).toHaveTextContent(
      "Could not parse the diff format. Paste a standard unified diff (--- / +++ / @@)"
    );
  });

  it("shows clear key error for missing or bad BYOK key and never echoes secret key in DOM", async () => {
    const secretKey = "sk-live-super-secret-token-987654";
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/generate-branches")) {
        return {
          ok: false,
          status: 401,
          json: async () => ({ detail: `Invalid API key: ${secretKey}` }),
        };
      }
      return undefined;
    });
    render(<App />);
    await loadCodeViaGitHub();

    fireEvent.click(screen.getByRole("button", { name: "Live LLM (BYOK)" }));

    // Missing key first
    fireEvent.click(screen.getByRole("button", { name: /Generate & Prune 3 Branches/ }));
    expect(screen.getByTestId("run-error")).toHaveTextContent(
      "API key is missing or invalid. Enter a valid key for the selected provider and try again."
    );

    // Bad key returned by server
    fireEvent.change(screen.getByLabelText("Provider API key"), {
      target: { value: secretKey },
    });
    fireEvent.click(screen.getByRole("button", { name: /Generate & Prune 3 Branches/ }));

    await waitFor(() => {
      expect(screen.getByTestId("run-error")).toHaveTextContent(
        "API key is missing or invalid. Enter a valid key for the selected provider and try again."
      );
    });
    expect(screen.getByTestId("run-error").textContent).not.toContain(secretKey);
    expect(document.body.textContent).not.toContain(secretKey);
  });

  it("shows network recovery message on Failed to fetch error", async () => {
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/branch-foresight")) {
        throw new TypeError("Failed to fetch");
      }
      return undefined;
    });
    render(<App />);
    await loadCodeViaGitHub();

    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));
    await waitFor(() => {
      expect(screen.getByTestId("run-error")).toHaveTextContent(
        "Network error while contacting the API. Check your connection and try again."
      );
    });
  });

  it("shows timeout recovery message on 504 cold start / timeout error", async () => {
    stubDefaultFetch(async (url) => {
      if (url.includes("/api/branch-foresight")) {
        return { ok: false, status: 504, json: async () => ({ detail: "Gateway timeout" }) };
      }
      return undefined;
    });
    render(<App />);
    await loadCodeViaGitHub();

    fireEvent.click(screen.getByRole("button", { name: /Run Foresight/ }));
    await waitFor(() => {
      expect(screen.getByTestId("run-error")).toHaveTextContent(
        "The server took too long to respond (cold start or timeout). Wait a moment and try again."
      );
    });
  });
});

describe("Agent Replays Tab", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    stubDefaultFetch();
  });

  it("renders branching tree SVG, interactive Selected Step card, Without/With Foresight cards, non-commit-only list with collapsed diffs, and all-commit message", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Agent Replays/ }));

    await waitFor(() => {
      expect(screen.getByLabelText("Recorded run, not a live agent")).toBeInTheDocument();
    });

    // Branching tree SVG renders with plain-English legend and no step slider
    const treeSvg = screen.getByRole("img", { name: "Example Branching Tree" });
    expect(treeSvg).toBeInTheDocument();
    expect(within(treeSvg as unknown as HTMLElement).getByText("Issue Start")).toBeInTheDocument();
    expect(screen.getByText("Resolved path")).toBeInTheDocument();
    expect(screen.getByText("Forked")).toBeInTheDocument();
    expect(screen.getByText("Vetoed")).toBeInTheDocument();
    expect(screen.getByText("Commit")).toBeInTheDocument();
    expect(screen.queryByRole("slider")).not.toBeInTheDocument();

    // Clicking a branch node updates the Selected Step card with plain-English explanation and collapsed diff/scores
    const selectedStepCard = screen.getByTestId("selected-step-card");
    fireEvent.click(screen.getByTestId("tree-node-r1__s1"));
    expect(within(selectedStepCard).getByText("Step 2")).toBeInTheDocument();
    expect(within(selectedStepCard).getByText("VETO")).toBeInTheDocument();
    expect(
      within(selectedStepCard).getByText(
        "Large unverified edit touches 12 caller files with no tests."
      )
    ).toBeInTheDocument();

    const selectedDiffDetails = within(selectedStepCard)
      .getByText("Show diff")
      .closest("details") as HTMLDetailsElement;
    expect(selectedDiffDetails.open).toBe(false);
    const selectedScoresDetails = within(selectedStepCard)
      .getByText("Scores")
      .closest("details") as HTMLDetailsElement;
    expect(selectedScoresDetails.open).toBe(false);
    fireEvent.click(within(selectedStepCard).getByText("Scores"));
    expect(selectedScoresDetails.open).toBe(true);
    expect(within(selectedScoresDetails).getByText("18.0%")).toBeInTheDocument();
    expect(within(selectedScoresDetails).getByText("72.0%")).toBeInTheDocument();
    expect(within(selectedScoresDetails).getByText("0.0090")).toBeInTheDocument();

    // Keyboard selection via Enter selects the FORK node
    fireEvent.keyDown(screen.getByTestId("tree-node-r1__s2"), { key: "Enter" });
    expect(within(selectedStepCard).getByText("Step 3")).toBeInTheDocument();
    expect(within(selectedStepCard).getByText("FORK")).toBeInTheDocument();
    expect(
      within(selectedStepCard).getByText(
        "Ensemble uncertainty exceeds fork threshold; exploring alternative."
      )
    ).toBeInTheDocument();

    // Side-by-side comparison cards leading with tokens
    const withoutCard = screen.getByRole("heading", { name: "Without Foresight" }).closest("section")!;
    const withCard = screen.getByRole("heading", { name: "With Foresight" }).closest("section")!;
    expect(within(withoutCard).getByText("9,800")).toBeInTheDocument();
    expect(within(withCard).getByText("5,600")).toBeInTheDocument();

    // Bottom offline caption
    expect(
      screen.getByText(
        "Offline replay of recorded runs. It does not show how a live agent would behave after a veto or backtrack."
      )
    ).toBeInTheDocument();

    // "What Foresight did" vertical list contains ONLY non-commit steps (VETO/FORK), excluding COMMIT
    const whatForesightSection = screen
      .getByRole("heading", { name: "What Foresight did" })
      .closest("section")!;
    expect(within(whatForesightSection).getByText("VETO")).toBeInTheDocument();
    expect(within(whatForesightSection).getByText("FORK")).toBeInTheDocument();
    expect(within(whatForesightSection).queryByText("COMMIT")).not.toBeInTheDocument();
    expect(
      within(whatForesightSection).queryByText("Committed step should not appear in What Foresight did.")
    ).not.toBeInTheDocument();
    expect(
      within(whatForesightSection).getByText(
        "Large unverified edit touches 12 caller files with no tests."
      )
    ).toBeInTheDocument();
    expect(
      within(whatForesightSection).getByText(
        "Ensemble uncertainty exceeds fork threshold; exploring alternative."
      )
    ).toBeInTheDocument();

    // "Show diff" collapsed by default and opens on click
    const diffSummaries = within(whatForesightSection).getAllByText("Show diff");
    expect(diffSummaries.length).toBe(2);
    const firstDiffDetails = diffSummaries[0].closest("details") as HTMLDetailsElement;
    expect(firstDiffDetails.open).toBe(false);
    fireEvent.click(diffSummaries[0]);
    expect(firstDiffDetails.open).toBe(true);
    expect(within(firstDiffDetails).getByText(/raise RuntimeError\('blocked'\)/)).toBeInTheDocument();

    // Switching to case with zero non-commit steps shows explicit message and resolved branch pill
    fireEvent.change(screen.getByLabelText("Recorded run, not a live agent"), {
      target: { value: "1" },
    });
    expect(
      screen.getByText("Foresight committed every step in this run.")
    ).toBeInTheDocument();
    expect(screen.getByText("✓ Resolved")).toBeInTheDocument();
  });
});

describe("Benchmarks Tab", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.sessionStorage.setItem("foresight_intro_seen", "1");
  });

  it("renders exact artifact parity from exported artifacts/benchmarks.json, p < 0.001 formatting, and collapsed Statistical details", async () => {
    const rawJson = fs.readFileSync(
      path.resolve(__dirname, "../../../artifacts/benchmarks.json"),
      "utf8"
    );
    const realBenchmarks = JSON.parse(rawJson);

    stubDefaultFetch(async (url) => {
      if (url.includes("/api/benchmarks")) {
        return { ok: true, json: async () => realBenchmarks };
      }
      return undefined;
    });

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Benchmarks/ }));

    const expectedAuroc = Number(realBenchmarks.loro_calibration.overall_auroc).toFixed(4);
    const expectedVetoPrecision = `${(
      Number(realBenchmarks.loro_calibration.veto_precision) * 100
    ).toFixed(2)}%`;
    const expectedFalseVeto = `${(
      Number(realBenchmarks.loro_calibration.false_veto_rate_on_pass) * 100
    ).toFixed(2)}%`;
    const expectedForesightReg = `${(
      Number(realBenchmarks.four_way_benchmark.foresight_tree_search.regression_rate) * 100
    ).toFixed(2)}%`;

    await waitFor(() => {
      expect(screen.getByText(expectedAuroc)).toBeInTheDocument();
    });
    expect(expectedVetoPrecision).toBe("98.95%");
    expect(screen.getByText(expectedVetoPrecision)).toBeInTheDocument();
    expect(screen.getByText(expectedFalseVeto)).toBeInTheDocument();
    expect(screen.getAllByText(expectedForesightReg).length).toBeGreaterThan(0);

    // Strongest-baseline comparison (3.07% Strong Heuristic alongside 6.80% Best-of-N)
    expect(
      screen.getByText("vs. 3.07% Strong Heuristic (strongest) · 6.80% Best-of-N")
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        `${realBenchmarks.dataset_stats.num_repos.toLocaleString()} repos (10-fold repo-disjoint) · ${realBenchmarks.dataset_stats.num_issues.toLocaleString()} issues`
      )
    ).toBeInTheDocument();

    const policyAssertions: Array<[string, string]> = [
      ["strong_heuristic", "Strong Heuristic Baseline"],
      ["matched_token_best_of_n", "Best-of-N (40k cap)"],
      ["depth1_prm", "Depth-1 PRM (Pre-Commit Only)"],
      ["foresight_tree_search", "Foresight Tree Search (Full)"],
    ];

    for (const [key, label] of policyAssertions) {
      const summary = realBenchmarks.four_way_benchmark[key];
      expect(summary.num_issues).toBe(1500);
      const row = screen.getByText(label).closest("tr");
      expect(row).not.toBeNull();
      const rowScope = within(row as HTMLElement);
      expect(
        rowScope.getByText(`${(Number(summary.clean_pass_rate) * 100).toFixed(2)}%`)
      ).toBeInTheDocument();
      expect(
        rowScope.getByText(`${(Number(summary.regression_rate) * 100).toFixed(2)}%`)
      ).toBeInTheDocument();
    }

    // Statistical details collapsed by default, with Foresight − Strong Heuristic first and p < 0.001
    const statsSummary = screen.getByText("Statistical details");
    const statsDetails = statsSummary.closest("details") as HTMLDetailsElement;
    expect(statsDetails.open).toBe(false);

    fireEvent.click(statsSummary);
    expect(statsDetails.open).toBe(true);

    const deltaRows = within(statsDetails).getAllByRole("row").slice(1); // skip thead row
    expect(deltaRows.length).toBeGreaterThan(0);
    expect(deltaRows[0]).toHaveTextContent("Foresight − Strong Heuristic");

    expect(within(statsDetails).getAllByText(/p < 0\.001/).length).toBeGreaterThan(0);
    expect(document.body.textContent).not.toMatch(/p\s*=\s*0\.000/);
  });
});

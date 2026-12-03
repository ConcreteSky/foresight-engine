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

function stubDefaultFetch(
  overrides?: (url: string, init?: RequestInit) => Promise<unknown> | unknown
) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (overrides) {
      const custom = await overrides(url, init);
      if (custom !== undefined) return custom;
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

describe("LiveSandbox Flows, Tab State, & Error Handling", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.sessionStorage.setItem("foresight_intro_seen", "1");
    stubDefaultFetch();
  });

  it("runs immediately on Try Example (handwritten) click and displays the verdict box", async () => {
    const fetchMock = stubDefaultFetch(async (url) => {
      if (url.includes("/api/branch-foresight")) {
        return {
          ok: true,
          json: async () =>
            buildBranchPayload("COMMIT", ["Example edit improves empty-string handling."]),
        };
      }
      return undefined;
    });

    render(<App />);
    fireEvent.click(screen.getAllByRole("button", { name: "Try Example (handwritten)" })[0]);

    await waitFor(() => {
      expect(screen.getByTestId("verdict-box")).toBeInTheDocument();
    });
    expect(screen.getByTestId("verdict-decision")).toHaveTextContent("COMMIT");
    expect(screen.getByText("Example edit improves empty-string handling.")).toBeInTheDocument();
    expect(
      fetchMock.mock.calls.some(([url]) => String(url).includes("/api/branch-foresight"))
    ).toBe(true);
  });

  it("preserves run result and verdict box across Benchmarks tab switch and hides Start here banner", async () => {
    render(<App />);

    expect(screen.getByTestId("first-run-bar")).toHaveTextContent("Start here:");

    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);
    await waitFor(() => {
      expect(screen.getByTestId("verdict-box")).toBeInTheDocument();
    });
    expect(screen.getByTestId("run-delta-bar")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Benchmarks/ }));
    expect(screen.queryByTestId("first-run-bar")).not.toBeInTheDocument();
    expect(screen.queryByText(/Start here:/)).not.toBeInTheDocument();
    expect(screen.getByText("0.7378")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Try It Live/ }));
    expect(screen.getByTestId("first-run-bar")).toBeInTheDocument();
    expect(screen.getByTestId("verdict-box")).toBeInTheDocument();
    expect(screen.getByTestId("run-delta-bar")).toBeInTheDocument();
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
    const runBtn = screen.getAllByRole("button", { name: /Run Foresight/ })[0];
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

  it("shows clear prompt when loading an empty GitHub URL", async () => {
    const fetchMock = stubDefaultFetch();
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

    fireEvent.click(screen.getByRole("button", { name: "Load PR / Repo" }));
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
    fireEvent.click(screen.getByRole("button", { name: "Load PR / Repo" }));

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
    fireEvent.click(screen.getByRole("button", { name: "Load PR / Repo" }));

    await waitFor(() => {
      expect(screen.getByTestId("github-error")).toHaveTextContent(
        "GitHub API rate limit reached. Wait a few minutes or paste a diff directly below."
      );
    });

    statusCode = 429;
    fireEvent.click(screen.getByRole("button", { name: "Load PR / Repo" }));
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
    fireEvent.click(screen.getByRole("button", { name: "Load PR / Repo" }));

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

    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);
    await waitFor(() => {
      expect(screen.getByTestId("run-error")).toHaveTextContent(
        "Diff or repository payload is too large (400 KB limit)."
      );
    });
  });

  it("shows Python-only message when diff contains no .py files", async () => {
    const fetchMock = stubDefaultFetch();
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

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
    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);

    expect(screen.getByTestId("run-error")).toHaveTextContent(
      "No Python (.py) files were found in this diff. Foresight currently analyzes Python code changes."
    );
  });

  it("shows prompt to provide a diff or try example when diff is empty", async () => {
    const fetchMock = stubDefaultFetch();
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

    const diffEditor = document.getElementById("diff-editor") as HTMLTextAreaElement;
    fireEvent.change(diffEditor, { target: { value: "   " } });
    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);

    expect(screen.getByTestId("run-error")).toHaveTextContent(
      "Provide a Python diff or click Try Example (handwritten) to run Foresight."
    );
  });

  it("shows unified diff format guidance when diff is malformed", async () => {
    const fetchMock = stubDefaultFetch();
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));

    const diffEditor = document.getElementById("diff-editor") as HTMLTextAreaElement;
    fireEvent.change(diffEditor, { target: { value: "this is not a unified diff" } });
    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);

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

    fireEvent.click(screen.getByRole("button", { name: "Live LLM (BYOK)" }));

    // Missing key first
    fireEvent.click(screen.getAllByRole("button", { name: /Generate & Prune 3 Branches/ })[0]);
    expect(screen.getByTestId("run-error")).toHaveTextContent(
      "API key is missing or invalid. Enter a valid key for the selected provider and try again."
    );

    // Bad key returned by server
    fireEvent.change(screen.getByLabelText("Provider API key"), {
      target: { value: secretKey },
    });
    fireEvent.click(screen.getAllByRole("button", { name: /Generate & Prune 3 Branches/ })[0]);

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

    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);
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

    fireEvent.click(screen.getAllByRole("button", { name: /Run Foresight/ })[0]);
    await waitFor(() => {
      expect(screen.getByTestId("run-error")).toHaveTextContent(
        "The server took too long to respond (cold start or timeout). Wait a moment and try again."
      );
    });
  });

  it("renders exact artifact parity from exported artifacts/benchmarks.json in Benchmarks tab", async () => {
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

    await waitFor(() => {
      expect(screen.getByText(expectedAuroc)).toBeInTheDocument();
    });
    expect(expectedVetoPrecision).toBe("98.95%");
    expect(screen.getByText(expectedVetoPrecision)).toBeInTheDocument();
    expect(
      screen.getByText(
        `${realBenchmarks.dataset_stats.num_repos} unseen repos · ${realBenchmarks.dataset_stats.num_issues} issues`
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
  });
});

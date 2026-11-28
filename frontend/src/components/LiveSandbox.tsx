import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  evaluateEdit,
  fetchPRDiff,
  type EvaluateResponsePayload,
} from "../api/client";

interface SandboxPreset {
  id: string;
  label: string;
  badge: string;
  issue: string;
  files: Record<string, string>;
  diff: string;
  prior: {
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
  deltaVeto: number;
  sigmaFork: number;
}

const PRESETS: SandboxPreset[] = [
  {
    id: "clean_fix",
    label: "1. Clean Surgical Fix",
    badge: "COMMIT",
    issue: "Fix ZeroDivisionError in safe_div when denominator is zero and add regression test.",
    files: {
      "pkg/math_ops.py":
        "def safe_div(a: float, b: float) -> float | None:\n    return a / b\n",
      "pkg/metrics.py":
        "from pkg.math_ops import safe_div\n\ndef ratio(hits: int, total: int) -> float | None:\n    return safe_div(hits, total)\n",
      "tests/test_math_ops.py":
        "from pkg.math_ops import safe_div\n\ndef test_div():\n    assert safe_div(10, 2) == 5.0\n",
    },
    diff: [
      "diff --git a/pkg/math_ops.py b/pkg/math_ops.py",
      "--- a/pkg/math_ops.py",
      "+++ b/pkg/math_ops.py",
      "@@ -1,2 +1,4 @@",
      " def safe_div(a: float, b: float) -> float | None:",
      "+    if b == 0:",
      "+        return None",
      "     return a / b",
      "diff --git a/tests/test_math_ops.py b/tests/test_math_ops.py",
      "--- a/tests/test_math_ops.py",
      "+++ b/tests/test_math_ops.py",
      "@@ -1,4 +1,7 @@",
      " from pkg.math_ops import safe_div",
      " ",
      " def test_div():",
      "     assert safe_div(10, 2) == 5.0",
      "+",
      "+def test_div_zero():",
      "+    assert safe_div(10, 0) is None",
    ].join("\n"),
    prior: {
      step_idx: 2,
      total_steps: 12,
      tokens_rem_frac: 0.85,
      prev_exit_code: 0,
      prev_test_pass_rate: 1.0,
      prev_tests_ran: 1,
      prog_score: 2.0,
      thrash_ratio_prev: 0.0,
      prev_v_post: 0.24,
    },
    deltaVeto: 0.103,
    sigmaFork: 0.045,
  },
  {
    id: "broken_slop",
    label: "2. High-Blast-Radius / Broken Slop",
    badge: "VETO",
    issue: "Fix timeout handling in execute_query without breaking existing callers.",
    files: {
      "core/engine.py":
        "def execute_query(sql: str, timeout: int = 30) -> list:\n    return [sql, timeout]\n",
      "api/search.py":
        "from core.engine import execute_query\n\ndef run_search(q: str):\n    return execute_query(q)\n",
      "api/reports.py":
        "from core.engine import execute_query\n\ndef run_report(q: str):\n    return execute_query(q, timeout=60)\n",
      "workers/sync.py":
        "from core.engine import execute_query\n\ndef sync_all():\n    return execute_query('SELECT 1')\n",
    },
    diff: [
      "diff --git a/core/engine.py b/core/engine.py",
      "--- a/core/engine.py",
      "+++ b/core/engine.py",
      "@@ -1,2 +1,6 @@",
      "-def execute_query(sql: str, timeout: int = 30) -> list:",
      "-    return [sql, timeout]",
      "+def execute_query(sql: str, retries: int, strict_mode: bool = True:",
      "+    # Broken syntax + signature break across 3 caller modules",
      "+    if retries > 0 and strict_mode:",
      "+        return ???",
    ].join("\n"),
    prior: {
      step_idx: 11,
      total_steps: 14,
      tokens_rem_frac: 0.2,
      prev_exit_code: 1,
      prev_test_pass_rate: 0.2,
      prev_tests_ran: 1,
      prog_score: 0.0,
      thrash_ratio_prev: 0.85,
      prev_v_post: 0.48,
    },
    deltaVeto: 0.103,
    sigmaFork: 0.06,
  },
  {
    id: "blind_spot",
    label: "3. Uncertain Core Refactor",
    badge: "FORK",
    issue: "Refactor cache invalidation across storage backends to avoid stale reads.",
    files: {
      "cache/store.py":
        "def invalidate_key(key: str) -> bool:\n    return bool(key)\n",
      "cache/router.py":
        "from cache.store import invalidate_key\n\ndef flush(k: str):\n    return invalidate_key(k)\n",
      "cache/replica.py":
        "from cache.store import invalidate_key\n\ndef sync_drop(k: str):\n    return invalidate_key(k)\n",
    },
    diff: [
      "diff --git a/cache/store.py b/cache/store.py",
      "--- a/cache/store.py",
      "+++ b/cache/store.py",
      "@@ -1,2 +1,8 @@",
      " def invalidate_key(key: str) -> bool:",
      "+    if ':' in key:",
      "+        prefix, _, suffix = key.partition(':')",
      "+        if prefix and suffix:",
      "+            return True",
      "+    for char in key:",
      "+        if char == '*':",
      "+            return False",
      "     return bool(key)",
    ].join("\n"),
    prior: {
      step_idx: 7,
      total_steps: 15,
      tokens_rem_frac: 0.52,
      prev_exit_code: 1,
      prev_test_pass_rate: 0.5,
      prev_tests_ran: 1,
      prog_score: 1.0,
      thrash_ratio_prev: 0.45,
      prev_v_post: 0.30,
    },
    deltaVeto: 0.12,
    sigmaFork: 0.008,
  },
];

export const LiveSandbox: React.FC = () => {
  const [presetId, setPresetId] = useState<string>(PRESETS[0].id);
  const [issue, setIssue] = useState<string>(PRESETS[0].issue);
  const [files, setFiles] = useState<Record<string, string>>(PRESETS[0].files);
  const [activeFile, setActiveFile] = useState<string>(Object.keys(PRESETS[0].files)[0]);
  const [diff, setDiff] = useState<string>(PRESETS[0].diff);
  const [prior, setPrior] = useState(PRESETS[0].prior);
  const [deltaVeto, setDeltaVeto] = useState<number>(PRESETS[0].deltaVeto);
  const [sigmaFork, setSigmaFork] = useState<number>(PRESETS[0].sigmaFork);
  const [tokenBudget, setTokenBudget] = useState<number>(30000);
  const [prUrl, setPrUrl] = useState<string>("");
  const [prStatus, setPrStatus] = useState<string | null>(null);

  const [result, setResult] = useState<EvaluateResponsePayload | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const debounceRef = useRef<number | null>(null);

  const runEval = useCallback(
    async (
      curIssue: string,
      curFiles: Record<string, string>,
      curDiff: string,
      curPrior: typeof PRESETS[0]["prior"],
      dVeto: number,
      sFork: number,
      budget: number
    ) => {
      setLoading(true);
      setError(null);
      try {
        const res = await evaluateEdit({
          issue_description: curIssue,
          repo_files: curFiles,
          proposed_diff: curDiff,
          prior_state: curPrior,
          gating_cfg: {
            delta_veto: dVeto,
            sigma_fork: sFork,
            token_budget: budget,
          },
        });
        setResult(res);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Evaluation error");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  // Auto-evaluate on initial load & debounced slider/preset updates
  useEffect(() => {
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      void runEval(issue, files, diff, prior, deltaVeto, sigmaFork, tokenBudget);
    }, 180);
    return () => {
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
    };
  }, [issue, files, diff, prior, deltaVeto, sigmaFork, tokenBudget, runEval]);

  const applyPreset = (p: SandboxPreset) => {
    setPresetId(p.id);
    setIssue(p.issue);
    setFiles({ ...p.files });
    setActiveFile(Object.keys(p.files)[0]);
    setDiff(p.diff);
    setPrior({ ...p.prior });
    setDeltaVeto(p.deltaVeto);
    setSigmaFork(p.sigmaFork);
    setPrStatus(null);
  };

  const handleDiffUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setDiff(reader.result.slice(0, 120000));
        setPrStatus(`Loaded ${file.name} (${file.size} bytes)`);
      }
    };
    reader.readAsText(file);
  };

  const handleLoadPR = async () => {
    if (!prUrl.trim()) return;
    setPrStatus("Fetching public GitHub PR diff…");
    try {
      const data = await fetchPRDiff(prUrl.trim());
      setDiff(data.diff);
      setIssue(`GitHub PR #${data.pr_number} on ${data.repo}`);
      setPrStatus(
        `Loaded ${data.repo}#${data.pr_number} (${data.source_diff_lines} src / ${data.test_diff_lines} test lines)`
      );
    } catch (err: unknown) {
      setPrStatus(err instanceof Error ? err.message : "Could not fetch PR diff");
    }
  };

  const decisionColor =
    result?.decision === "COMMIT"
      ? "var(--emerald)"
      : result?.decision === "VETO"
        ? "var(--red)"
        : "var(--gold)";

  const modifiedNodes = result?.modified_files.length
    ? result.modified_files
    : Object.keys(files).slice(0, 1);
  const callerNodes = result?.impacted_files ?? [];

  return (
    <div>
      {/* Preset bar */}
      <div className="controls-row" style={{ justifyContent: "space-between" }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`preset-btn ${presetId === p.id ? "active" : ""}`}
              onClick={() => applyPreset(p)}
            >
              <span>{p.label}</span>
              <span
                className={`badge ${
                  p.badge === "COMMIT" ? "golden" : p.badge === "VETO" ? "cutoff" : "blind"
                }`}
                style={{ marginLeft: 8 }}
              >
                {p.badge}
              </span>
            </button>
          ))}
        </div>

        <button
          type="button"
          className="run-btn"
          onClick={() => void runEval(issue, files, diff, prior, deltaVeto, sigmaFork, tokenBudget)}
          disabled={loading}
        >
          {loading ? "Evaluating…" : "Run Foresight"}
        </button>
      </div>

      <div className="sandbox-grid">
        {/* Left: User Input Panel */}
        <section className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <h3 style={{ margin: 0, fontSize: "0.98rem" }}>Input: Codebase, Proposed Diff &amp; Gate</h3>
            <label className="upload-label">
              Upload .diff / .patch
              <input type="file" accept=".diff,.patch,.txt" onChange={handleDiffUpload} hidden />
            </label>
          </div>

          <div className="field-group">
            <label htmlFor="issue-input" className="metric-label">
              Issue / Task Description
            </label>
            <input
              id="issue-input"
              type="text"
              className="text-input"
              value={issue}
              onChange={(e) => setIssue(e.target.value)}
            />
          </div>

          {/* Optional public GitHub PR loader */}
          <div className="field-group">
            <label htmlFor="pr-url-input" className="metric-label">
              Or Load Public GitHub PR Diff
            </label>
            <div style={{ display: "flex", gap: 8 }}>
              <input
                id="pr-url-input"
                type="url"
                className="text-input"
                placeholder="https://github.com/owner/repo/pull/123"
                value={prUrl}
                onChange={(e) => setPrUrl(e.target.value)}
              />
              <button type="button" className="tab-btn" onClick={() => void handleLoadPR()}>
                Fetch PR
              </button>
            </div>
            {prStatus && (
              <div className="mono" style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 4 }}>
                {prStatus}
              </div>
            )}
          </div>

          {/* Mini-repo file tabs */}
          <div className="field-group">
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 6 }}>
              {Object.keys(files).map((fname) => (
                <button
                  key={fname}
                  type="button"
                  className={`file-tab mono ${activeFile === fname ? "active" : ""}`}
                  onClick={() => setActiveFile(fname)}
                >
                  {fname}
                </button>
              ))}
            </div>
            <textarea
              aria-label="Repository file editor"
              className="code-editor mono"
              rows={5}
              value={files[activeFile] ?? ""}
              onChange={(e) => setFiles({ ...files, [activeFile]: e.target.value })}
            />
          </div>

          {/* Proposed Unified Diff */}
          <div className="field-group">
            <label htmlFor="diff-editor" className="metric-label">
              Proposed Unified Diff (Evaluated Before Execution)
            </label>
            <textarea
              id="diff-editor"
              className="code-editor mono"
              rows={8}
              value={diff}
              onChange={(e) => setDiff(e.target.value)}
            />
          </div>

          {/* Live Threshold Sliders */}
          <div className="slider-grid">
            <div className="metric-box">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem" }}>
                <label htmlFor="delta-veto-slider">Veto Threshold (δ_veto)</label>
                <strong className="mono">{deltaVeto.toFixed(3)}</strong>
              </div>
              <input
                id="delta-veto-slider"
                type="range"
                min={0.01}
                max={0.4}
                step={0.005}
                value={deltaVeto}
                onChange={(e) => setDeltaVeto(Number(e.target.value))}
                style={{ width: "100%", marginTop: 6 }}
              />
            </div>

            <div className="metric-box">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem" }}>
                <label htmlFor="sigma-fork-slider">Fork Threshold (σ_fork)</label>
                <strong className="mono">{sigmaFork.toFixed(3)}</strong>
              </div>
              <input
                id="sigma-fork-slider"
                type="range"
                min={0.002}
                max={0.12}
                step={0.002}
                value={sigmaFork}
                onChange={(e) => setSigmaFork(Number(e.target.value))}
                style={{ width: "100%", marginTop: 6 }}
              />
            </div>

            <div className="metric-box">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem" }}>
                <label htmlFor="budget-slider">Token Budget (B_rem)</label>
                <strong className="mono">{tokenBudget.toLocaleString()}</strong>
              </div>
              <input
                id="budget-slider"
                type="range"
                min={2000}
                max={50000}
                step={1000}
                value={tokenBudget}
                onChange={(e) => setTokenBudget(Number(e.target.value))}
                style={{ width: "100%", marginTop: 6 }}
              />
            </div>
          </div>
        </section>

        {/* Right: Live Engine Verdict & AST Call-Graph */}
        <section className="card">
          {error && (
            <div className="card" style={{ borderColor: "var(--red)", marginBottom: 12 }}>
              {error}
            </div>
          )}

          {result ? (
            <>
              <div
                className="decision-banner"
                style={{ borderColor: decisionColor }}
                data-testid="live-decision-banner"
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <div>
                    <div className="metric-label">PRE-COMMIT 3-WAY GATE VERDICT</div>
                    <div className="mono" style={{ fontSize: "1.45rem", fontWeight: 700, color: decisionColor }}>
                      {result.decision}
                    </div>
                  </div>
                  <div style={{ textAlign: "right" }}>
                    <span className="badge mono">{result.model_source}</span>
                    <div className="mono" style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: 4 }}>
                      ΔV = {result.advantage >= 0 ? "+" : ""}
                      {result.advantage.toFixed(4)} · σ = {result.sigma.toFixed(4)}
                    </div>
                  </div>
                </div>
                <p style={{ margin: "8px 0 0", fontSize: "0.86rem", color: "var(--text)" }}>
                  {result.rationale}
                </p>
              </div>

              {/* Live 2D SVG AST Call-Graph Blast Radius */}
              <div style={{ marginTop: 14 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="metric-label">Live Python AST Call-Graph Blast Radius</span>
                  <span className="mono" style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
                    {result.blast_radius} caller file(s) · AST {result.ast_parse_ok ? "VALID" : "SYNTAX ERROR"}
                  </span>
                </div>
                <svg
                  role="img"
                  aria-label="Live AST Call-Graph Blast Radius"
                  width="100%"
                  viewBox="0 0 520 165"
                  style={{ background: "#0b0e14", borderRadius: 6, border: "1px solid var(--border)" }}
                >
                  {modifiedNodes.slice(0, 3).map((mfile, i) => {
                    const y = 42 + i * 44;
                    return (
                      <g key={`mod-${mfile}`}>
                        <rect
                          x={18}
                          y={y - 16}
                          width={175}
                          height={32}
                          rx={6}
                          fill="#1c222b"
                          stroke={result.ast_parse_ok ? "#f59e0b" : "#ef4444"}
                          strokeWidth={2}
                        />
                        <text x={105} y={y + 4} textAnchor="middle" fill="#e6edf3" fontSize="11" fontFamily="var(--mono)">
                          {mfile.slice(0, 22)}
                        </text>
                      </g>
                    );
                  })}

                  {callerNodes.length > 0 ? (
                    callerNodes.slice(0, 3).map((cfile, j) => {
                      const cy = 42 + j * 44;
                      const sym = result.caller_edges.find((e) => e.caller_file === cfile)?.symbol ?? "calls";
                      return (
                        <g key={`caller-${cfile}`}>
                          <line
                            x1={193}
                            y1={42}
                            x2={322}
                            y2={cy}
                            stroke={result.decision === "VETO" ? "#ef4444" : "#58a6ff"}
                            strokeWidth={2}
                            strokeDasharray={result.decision === "VETO" ? "5 4" : undefined}
                          />
                          <text x={258} y={(42 + cy) / 2 - 4} textAnchor="middle" fill="#8b949e" fontSize="9.5" fontFamily="var(--mono)">
                            {sym}()
                          </text>
                          <rect
                            x={322}
                            y={cy - 16}
                            width={180}
                            height={32}
                            rx={6}
                            fill="#161b22"
                            stroke={result.decision === "VETO" ? "#ef4444" : "#22c55e"}
                            strokeWidth={1.8}
                          />
                          <text x={412} y={cy + 4} textAnchor="middle" fill="#e6edf3" fontSize="11" fontFamily="var(--mono)">
                            {cfile.slice(0, 22)}
                          </text>
                        </g>
                      );
                    })
                  ) : (
                    <text x={360} y={84} textAnchor="middle" fill="#8b949e" fontSize="11" fontFamily="var(--mono)">
                      No external caller files impacted (fan-in = 0)
                    </text>
                  )}
                </svg>
              </div>

              {/* Real M_pre Metrics */}
              <div className="metric-grid" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
                <div className="metric-box">
                  <div className="metric-label">Hidden-Test Survival</div>
                  <div className="metric-val mono" style={{ color: "var(--emerald)" }}>
                    {(result.p_pass * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Regression Risk</div>
                  <div className="metric-val mono" style={{ color: "var(--red)" }}>
                    {(result.p_reg * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Diff Hygiene</div>
                  <div className="metric-val mono">{(result.q_hygiene * 100).toFixed(1)}%</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Epistemic Spread (σ)</div>
                  <div className="metric-val mono">±{result.sigma.toFixed(4)}</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Source / Test Diff</div>
                  <div className="metric-val mono">
                    {result.source_diff_lines} / {result.test_diff_lines}
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Cyclomatic Δ / Cosine</div>
                  <div className="metric-val mono">
                    {result.cyclomatic_delta >= 0 ? "+" : ""}
                    {result.cyclomatic_delta} / {result.issue_symbol_cosine.toFixed(2)}
                  </div>
                </div>
              </div>

              {/* 5-Model Ensemble Predictions */}
              <div className="metric-box" style={{ marginTop: 10 }}>
                <div className="metric-label">5-Model PRM Ensemble Member Values (V_pre)</div>
                <div className="mono" style={{ fontSize: "0.78rem", marginTop: 4, color: "var(--muted)" }}>
                  {result.member_values.map((v, idx) => `M${idx + 1}: ${v.toFixed(3)}`).join("  ·  ")}
                </div>
              </div>

              {/* Live Backtrack Summary Preview on VETO */}
              {result.backtrack_preview && (
                <div style={{ marginTop: 12 }}>
                  <div className="metric-label">Injected Rollback Context Preview</div>
                  <pre className="diff-box mono" style={{ borderColor: "var(--red)" }}>
                    {result.backtrack_preview}
                  </pre>
                </div>
              )}
            </>
          ) : (
            <p style={{ color: "var(--muted)" }}>Running live Pre-Commit evaluation…</p>
          )}
        </section>
      </div>
    </div>
  );
};

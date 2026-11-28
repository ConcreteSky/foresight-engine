import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  evaluateEdit,
  fetchPRDiff,
  type EvaluateResponsePayload,
} from "../api/client";

interface SandboxPreset {
  id: string;
  index: string;
  label: string;
  expected: "COMMIT" | "VETO" | "FORK";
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
    v_post_prev: number;
  };
  deltaVeto: number;
  sigmaFork: number;
}

const PRESETS: SandboxPreset[] = [
  {
    id: "clean_surgical",
    index: "01",
    label: "Clean Surgical Fix",
    expected: "COMMIT",
    issue: "Guard ZeroDivisionError in math_ops.safe_div when denominator is zero and add unit test.",
    files: {
      "math_ops.py": "def safe_div(a: float, b: float) -> float | None:\n    return a / b\n",
      "service.py": "from math_ops import safe_div\n\ndef ratio(x: int, y: int):\n    return safe_div(x, y)\n",
      "test_math_ops.py": "from math_ops import safe_div\n\ndef test_div():\n    assert safe_div(10, 2) == 5.0\n",
    },
    diff: [
      "diff --git a/math_ops.py b/math_ops.py",
      "--- a/math_ops.py",
      "+++ b/math_ops.py",
      "@@ -1,2 +1,4 @@",
      " def safe_div(a: float, b: float) -> float | None:",
      "+    if b == 0:",
      "+        return None",
      "     return a / b",
      "diff --git a/test_math_ops.py b/test_math_ops.py",
      "--- a/test_math_ops.py",
      "+++ b/test_math_ops.py",
      "@@ -1,4 +1,7 @@",
      " from math_ops import safe_div",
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
      v_post_prev: 0.28,
    },
    deltaVeto: 0.1032,
    sigmaFork: 0.095,
  },
  {
    id: "high_blast_slop",
    index: "02",
    label: "High-Blast-Radius Slop",
    expected: "VETO",
    issue: "Handle malformed whitespace in core.parse_record without breaking downstream callers.",
    files: {
      "core.py": "def parse_record(raw: str) -> dict:\n    return {'raw': raw.strip()}\n",
      "api.py": "from core import parse_record\n\ndef handle(body: str):\n    return parse_record(body)\n",
      "cli.py": "from core import parse_record\n\ndef main(arg: str):\n    return parse_record(arg)\n",
      "worker.py": "from core import parse_record\n\ndef consume(msg: str):\n    return parse_record(msg)\n",
      "exporter.py": "from core import parse_record\n\ndef dump(line: str):\n    return parse_record(line)\n",
    },
    diff: [
      "diff --git a/core.py b/core.py",
      "--- a/core.py",
      "+++ b/core.py",
      "@@ -1,2 +1,7 @@",
      "-def parse_record(raw: str) -> dict:",
      "-    return {'raw': raw.strip()}",
      "+def parse_record(raw: str, schema: dict, strict: bool = True:",
      "+    # Signature rewrite + syntax error impacting 4 downstream modules, zero tests",
      "+    if strict and schema:",
      "+        return ???",
    ].join("\n"),
    prior: {
      step_idx: 11,
      total_steps: 12,
      tokens_rem_frac: 0.12,
      prev_exit_code: 1,
      prev_test_pass_rate: 0.1,
      prev_tests_ran: 1,
      prog_score: 0.0,
      thrash_ratio_prev: 0.85,
      v_post_prev: 0.55,
    },
    deltaVeto: 0.1032,
    sigmaFork: 0.095,
  },
  {
    id: "uncertain_refactor",
    index: "03",
    label: "Uncertain Core Refactor",
    expected: "FORK",
    issue: "Refactor cache invalidation across storage backends to avoid stale reads.",
    files: {
      "cache_store.py": "def invalidate_key(key: str) -> bool:\n    return bool(key)\n",
      "router.py": "from cache_store import invalidate_key\n\ndef flush(k: str):\n    return invalidate_key(k)\n",
      "replica.py": "from cache_store import invalidate_key\n\ndef sync_drop(k: str):\n    return invalidate_key(k)\n",
    },
    diff: [
      "diff --git a/cache_store.py b/cache_store.py",
      "--- a/cache_store.py",
      "+++ b/cache_store.py",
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
      step_idx: 6,
      total_steps: 12,
      tokens_rem_frac: 0.5,
      prev_exit_code: 1,
      prev_test_pass_rate: 0.5,
      prev_tests_ran: 1,
      prog_score: 1.0,
      thrash_ratio_prev: 0.4,
      v_post_prev: 0.36,
    },
    deltaVeto: 0.1032,
    sigmaFork: 0.0253,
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
  const [tokenBudget, setTokenBudget] = useState<number>(40000);

  const [showPrLoader, setShowPrLoader] = useState<boolean>(false);
  const [prUrl, setPrUrl] = useState<string>("");
  const [prStatus, setPrStatus] = useState<string | null>(null);

  const [result, setResult] = useState<EvaluateResponsePayload | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const debounceRef = useRef<number | null>(null);

  const runEvaluation = useCallback(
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
          gating: {
            delta_veto: dVeto,
            sigma_fork: sFork,
            token_budget: budget,
          },
        });
        setResult(res);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Evaluation failed");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      void runEvaluation(issue, files, diff, prior, deltaVeto, sigmaFork, tokenBudget);
    }, 250);
    return () => {
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
    };
  }, [issue, files, diff, prior, deltaVeto, sigmaFork, tokenBudget, runEvaluation]);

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
        setDiff(reader.result.slice(0, 140000));
        setPrStatus(`Loaded ${file.name}`);
      }
    };
    reader.readAsText(file);
  };

  const handleFetchPR = async () => {
    if (!prUrl.trim()) return;
    setPrStatus("Fetching public PR diff…");
    try {
      const data = await fetchPRDiff(prUrl.trim());
      setDiff(data.diff);
      setIssue(`GitHub PR #${data.pr_number} on ${data.repo}`);
      setPrStatus(`Loaded ${data.repo}#${data.pr_number} (${data.files.length} files)`);
    } catch (err: unknown) {
      setPrStatus(err instanceof Error ? err.message : "Could not fetch PR diff");
    }
  };

  const verdictClass =
    result?.decision === "VETO"
      ? "veto"
      : result?.decision === "FORK"
        ? "fork"
        : "commit";

  const modifiedNodes = result?.modified_files.length
    ? result.modified_files
    : Object.keys(files).slice(0, 1);
  const callerNodes = result?.impacted_files ?? [];

  return (
    <div>
      {/* Top Preset Strip */}
      <div className="preset-strip">
        <div className="preset-group">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`preset-block ${presetId === p.id ? "active" : ""}`}
              onClick={() => applyPreset(p)}
            >
              <span className="mono" style={{ color: "var(--pencil-mid)" }}>
                {p.index} ·
              </span>
              <span>{p.label}</span>
              <span className={`tag ${p.expected === "VETO" ? "veto" : p.expected === "COMMIT" ? "commit" : ""}`}>
                {p.expected}
              </span>
            </button>
          ))}
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <label className="btn-secondary">
            Upload .diff
            <input type="file" accept=".diff,.patch,.txt" onChange={handleDiffUpload} hidden />
          </label>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setShowPrLoader((prev) => !prev)}
          >
            Load GitHub PR
          </button>
        </div>
      </div>

      {showPrLoader && (
        <div className="panel" style={{ marginBottom: 20, padding: 14 }}>
          <label htmlFor="pr-url-input" className="field-label">
            Public GitHub PR URL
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
            <button type="button" className="btn-secondary" onClick={() => void handleFetchPR()}>
              Fetch
            </button>
          </div>
          {prStatus && (
            <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)", marginTop: 6 }}>
              {prStatus}
            </div>
          )}
        </div>
      )}

      {/* 2-Column Workspace */}
      <div className="workspace-grid">
        {/* Left Column: Inputs */}
        <section className="panel">
          <div className="field-group">
            <label htmlFor="issue-input" className="field-label">
              Issue Description
            </label>
            <input
              id="issue-input"
              type="text"
              className="text-input"
              value={issue}
              onChange={(e) => setIssue(e.target.value)}
            />
          </div>

          <div className="field-group">
            <span className="field-label">Mini-Repo Python Files</span>
            <div className="file-tabs">
              {Object.keys(files).map((fname) => (
                <button
                  key={fname}
                  type="button"
                  className={`file-tab ${activeFile === fname ? "active" : ""}`}
                  onClick={() => setActiveFile(fname)}
                >
                  {fname}
                </button>
              ))}
            </div>
            <textarea
              aria-label="Repository file editor"
              className="code-editor"
              rows={5}
              value={files[activeFile] ?? ""}
              onChange={(e) => setFiles({ ...files, [activeFile]: e.target.value })}
            />
          </div>

          <div className="field-group">
            <label htmlFor="diff-editor" className="field-label">
              Proposed Unified Diff
            </label>
            <textarea
              id="diff-editor"
              className="code-editor"
              rows={8}
              value={diff}
              onChange={(e) => setDiff(e.target.value)}
            />
          </div>

          <div className="slider-grid">
            <div className="slider-box">
              <div className="slider-head">
                <label htmlFor="delta-veto-slider">δ_veto</label>
                <span className="mono" style={{ color: "var(--ink-white)" }}>
                  {deltaVeto.toFixed(4)}
                </span>
              </div>
              <input
                id="delta-veto-slider"
                type="range"
                min={0.02}
                max={0.3}
                step={0.005}
                value={deltaVeto}
                onChange={(e) => setDeltaVeto(Number(e.target.value))}
              />
            </div>

            <div className="slider-box">
              <div className="slider-head">
                <label htmlFor="sigma-fork-slider">σ_fork</label>
                <span className="mono" style={{ color: "var(--ink-white)" }}>
                  {sigmaFork.toFixed(4)}
                </span>
              </div>
              <input
                id="sigma-fork-slider"
                type="range"
                min={0.005}
                max={0.1}
                step={0.002}
                value={sigmaFork}
                onChange={(e) => setSigmaFork(Number(e.target.value))}
              />
            </div>

            <div className="slider-box">
              <div className="slider-head">
                <label htmlFor="budget-slider">Token Budget</label>
                <span className="mono" style={{ color: "var(--ink-white)" }}>
                  {(tokenBudget / 1000).toFixed(0)}k
                </span>
              </div>
              <input
                id="budget-slider"
                type="range"
                min={10000}
                max={80000}
                step={2000}
                value={tokenBudget}
                onChange={(e) => setTokenBudget(Number(e.target.value))}
              />
            </div>
          </div>

          <button
            type="button"
            className="btn-primary"
            style={{ width: "100%" }}
            disabled={loading}
            onClick={() => void runEvaluation(issue, files, diff, prior, deltaVeto, sigmaFork, tokenBudget)}
          >
            {loading ? "Evaluating…" : "Run Foresight"}
          </button>
        </section>

        {/* Right Column: Live Engine Output */}
        <section className="panel">
          {error && (
            <div className="verdict-banner veto" style={{ marginBottom: 16 }}>
              <span style={{ color: "var(--veto-red)", fontSize: "0.85rem" }}>{error}</span>
            </div>
          )}

          {result ? (
            <>
              <div className={`verdict-banner ${verdictClass}`} data-testid="live-decision-banner">
                <div className="verdict-head">
                  <div>
                    <div className="verdict-word" style={{ color: result.decision === "VETO" ? "var(--veto-red)" : "var(--ink-white)" }}>
                      {result.decision === "VETO" ? (
                        <span className="crimson-dot" />
                      ) : (
                        <span className="fremen-dot" />
                      )}
                      <span>{result.decision}</span>
                    </div>
                    <div className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)", marginTop: 4 }}>
                      Real 5-Model PRM · live ast.parse()
                    </div>
                  </div>
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--pencil-light)", textAlign: "right" }}>
                    ΔV {result.advantage >= 0 ? "+" : ""}
                    {result.advantage.toFixed(4)}
                    <br />
                    σ {result.sigma.toFixed(4)}
                  </div>
                </div>
                <p style={{ margin: "10px 0 0", fontSize: "0.85rem", color: "var(--pencil-bright)" }}>
                  {result.reason}
                </p>
              </div>

              {/* Live 2D Monochrome AST Call-Graph SVG */}
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="field-label" style={{ margin: 0 }}>
                    Live 2D AST Call-Graph
                  </span>
                  <span className="mono" style={{ fontSize: "0.74rem", color: "var(--pencil-light)" }}>
                    AST {result.ast_parse_ok ? "OK" : "SYNTAX ERROR"} · {result.call_graph_fan_in} caller(s)
                  </span>
                </div>
                <svg
                  role="img"
                  aria-label="Live AST Call-Graph Blast Radius"
                  width="100%"
                  viewBox="0 0 520 180"
                  style={{ background: "#080808", border: "1px solid var(--pencil-faint)", borderRadius: 2 }}
                >
                  {modifiedNodes.slice(0, 2).map((mfile, i) => {
                    const y = 46 + i * 54;
                    return (
                      <g key={`mod-${mfile}`}>
                        <rect
                          x={16}
                          y={y - 16}
                          width={170}
                          height={32}
                          rx={2}
                          fill="#141414"
                          stroke={result.ast_parse_ok ? "#d4d4d4" : "#dc2626"}
                          strokeWidth={1.2}
                          strokeDasharray={result.ast_parse_ok ? undefined : "4 3"}
                        />
                        <circle cx={28} cy={y} r={3} fill={result.ast_parse_ok ? "#1d6fff" : "#dc2626"} />
                        <text x={38} y={y + 4} fill="#ffffff" fontSize="11" fontFamily="var(--font-mono)">
                          {mfile.slice(0, 19)}
                        </text>
                      </g>
                    );
                  })}

                  {callerNodes.length > 0 ? (
                    callerNodes.slice(0, 4).map((cfile, j) => {
                      const cy = 28 + j * 40;
                      const edge = result.caller_edges.find((e) => e.source === cfile);
                      return (
                        <g key={`caller-${cfile}`}>
                          <line
                            x1={186}
                            y1={46}
                            x2={326}
                            y2={cy}
                            stroke={result.decision === "VETO" ? "#dc2626" : "#6e6e6e"}
                            strokeWidth={1.2}
                            strokeDasharray={result.decision === "VETO" ? "4 3" : undefined}
                          />
                          {edge && (
                            <text
                              x={256}
                              y={(46 + cy) / 2 - 3}
                              textAnchor="middle"
                              fill="#a3a3a3"
                              fontSize="9"
                              fontFamily="var(--font-mono)"
                            >
                              {edge.symbol}()
                            </text>
                          )}
                          <rect
                            x={326}
                            y={cy - 14}
                            width={176}
                            height={28}
                            rx={2}
                            fill="#0f0f0f"
                            stroke={result.decision === "VETO" ? "#dc2626" : "#383838"}
                            strokeWidth={1.1}
                            strokeDasharray={result.decision === "VETO" ? "4 3" : undefined}
                          />
                          <text x={338} y={cy + 4} fill="#d4d4d4" fontSize="10.5" fontFamily="var(--font-mono)">
                            {cfile.slice(0, 21)}
                          </text>
                        </g>
                      );
                    })
                  ) : (
                    <text x={355} y={92} textAnchor="middle" fill="#6e6e6e" fontSize="11" fontFamily="var(--font-mono)">
                      No external caller files impacted (fan-in = 0)
                    </text>
                  )}
                </svg>
              </div>

              {/* 4 Legible Metric Blocks (2x2 Grid) */}
              <div className="metric-grid-2x2">
                <div className="metric-cell">
                  <div className="metric-cell-label">Test Survival (p_pass)</div>
                  <div className="metric-cell-val">{(result.p_pass * 100).toFixed(1)}%</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-cell-label">Regression Risk (p_reg)</div>
                  <div
                    className="metric-cell-val"
                    style={{ color: result.p_reg > 0.35 ? "var(--veto-red)" : "var(--ink-white)" }}
                  >
                    {(result.p_reg * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="metric-cell">
                  <div className="metric-cell-label">Blast Radius (Callers)</div>
                  <div className="metric-cell-val">{result.call_graph_fan_in} files</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-cell-label">Uncertainty (σ) · Src/Test</div>
                  <div className="metric-cell-val">
                    ±{result.sigma.toFixed(3)} · {result.source_diff_lines}/{result.test_diff_lines}
                  </div>
                </div>
              </div>

              {result.backtrack_preview && (
                <pre className="backtrack-box">{result.backtrack_preview}</pre>
              )}
            </>
          ) : (
            <p className="mono" style={{ color: "var(--pencil-mid)", fontSize: "0.82rem" }}>
              Running live Pre-Commit evaluation…
            </p>
          )}
        </section>
      </div>
    </div>
  );
};

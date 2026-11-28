import React, { useMemo, useState } from "react";
import {
  loadGitHubProject,
  runBranchForesight,
  type BranchForesightResponsePayload,
  type BranchTreeNode,
  type TrajectoryTree,
} from "../api/client";

interface LiveSandboxProps {
  trajectories: TrajectoryTree[];
}

const DEFAULT_PROJECT_FILES: Record<string, string> = {
  "parser/records.py":
    "def parse_record(raw: str) -> dict:\n    return {'raw': raw.strip()}\n",
  "api/handler.py":
    "from parser.records import parse_record\n\ndef handle_request(payload: str):\n    return parse_record(payload)\n",
  "cli/main.py":
    "from parser.records import parse_record\n\ndef run_cli(line: str):\n    return parse_record(line)\n",
  "workers/batch.py":
    "from parser.records import parse_record\n\ndef process_batch(lines: list[str]):\n    return [parse_record(x) for x in lines]\n",
};

const DEFAULT_DIFF = [
  "diff --git a/parser/records.py b/parser/records.py",
  "--- a/parser/records.py",
  "+++ b/parser/records.py",
  "@@ -1,2 +1,4 @@",
  " def parse_record(raw: str) -> dict:",
  "+    if not raw or not raw.strip():",
  "+        return {}",
  "     return {'raw': raw.strip()}",
].join("\n");

export const LiveSandbox: React.FC<LiveSandboxProps> = ({ trajectories }) => {
  const [projectName, setProjectName] = useState<string>("Workspace (drop your folder or load GitHub repo)");
  const [issue, setIssue] = useState<string>(
    "Handle empty whitespace strings in parse_record without breaking api/cli/worker callers."
  );
  const [files, setFiles] = useState<Record<string, string>>(DEFAULT_PROJECT_FILES);
  const [activeFile, setActiveFile] = useState<string>(Object.keys(DEFAULT_PROJECT_FILES)[0]);
  const [diff, setDiff] = useState<string>(DEFAULT_DIFF);

  // Explicit gating & backtrack controls (NO silent auto-debounce!)
  const [deltaVeto, setDeltaVeto] = useState<number>(0.1032);
  const [sigmaFork, setSigmaFork] = useState<number>(0.0253);
  const [tokenBudget, setTokenBudget] = useState<number>(40000);
  const [nMax, setNMax] = useState<number>(2);

  // Ingestion state
  const [githubUrl, setGithubUrl] = useState<string>("");
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const [ingesting, setIngesting] = useState<boolean>(false);
  const [showSweSamples, setShowSweSamples] = useState<boolean>(false);

  // Branching execution state + Run Delta tracking
  const [result, setResult] = useState<BranchForesightResponsePayload | null>(null);
  const [prevSummary, setPrevSummary] = useState<BranchForesightResponsePayload["summary"] | null>(null);
  const [runCount, setRunCount] = useState<number>(0);
  const [dirty, setDirty] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  // Custom follow-up step appending
  const [customSteps, setCustomSteps] = useState<
    Array<{ parent_node_id: string; action_summary: string; proposed_diff: string }>
  >([]);
  const [followUpSummary, setFollowUpSummary] = useState<string>("");
  const [followUpDiff, setFollowUpDiff] = useState<string>("");

  const markDirty = () => setDirty(true);

  const handleRunForesight = async (
    overrideCustom?: Array<{ parent_node_id: string; action_summary: string; proposed_diff: string }>
  ) => {
    setLoading(true);
    setError(null);
    const stepsToSend = overrideCustom ?? customSteps;
    try {
      const res = await runBranchForesight({
        issue_description: issue,
        repo_files: files,
        proposed_diff: diff,
        gating: {
          delta_veto: deltaVeto,
          sigma_fork: sigmaFork,
          token_budget: tokenBudget,
        },
        backtrack: {
          gamma_fail: 0.25,
          delta_hyst: 0.06,
          n_max: nMax,
        },
        custom_next_steps: stepsToSend,
      });
      if (result) setPrevSummary(result.summary);
      setResult(res);
      setRunCount((c) => c + 1);
      setDirty(false);
      setSelectedNodeId(res.tree_nodes[1]?.node_id ?? res.tree_nodes[0]?.node_id ?? null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Branching evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  // 1. Local Python Folder Upload (client-side, instant, works on private repos)
  const handleFolderUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || !fileList.length) return;
    setIngesting(true);
    setIngestStatus("Reading local Python folder…");
    const loaded: Record<string, string> = {};
    let loadedDiff = "";
    let totalBytes = 0;

    const arr = Array.from(fileList);
    for (const f of arr) {
      const rel = ((f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name).replace(
        /^[^/]+\//,
        ""
      );
      if (rel.includes("node_modules") || rel.includes(".venv") || rel.includes("__pycache__")) {
        continue;
      }
      if ((rel.endsWith(".diff") || rel.endsWith(".patch")) && !loadedDiff && f.size < 140000) {
        loadedDiff = await f.text();
        continue;
      }
      if (!rel.endsWith(".py") || Object.keys(loaded).length >= 40) continue;
      if (f.size > 45000 || totalBytes + f.size > 380000) continue;
      const text = await f.text();
      loaded[rel] = text;
      totalBytes += f.size;
    }

    const keys = Object.keys(loaded).sort();
    if (!keys.length) {
      setIngestStatus("No .py files found in the selected folder (limit 40 files / 380 KB).");
      setIngesting(false);
      return;
    }

    const rootFolder =
      ((arr[0] as File & { webkitRelativePath?: string }).webkitRelativePath || "local-project").split("/")[0];
    setProjectName(`Local Folder: ${rootFolder} (${keys.length} .py files)`);
    setFiles(loaded);
    setActiveFile(keys[0]);
    if (loadedDiff) setDiff(loadedDiff);
    setCustomSteps([]);
    setIngestStatus(`Loaded ${keys.length} Python files locally (zero upload until Run Foresight).`);
    setDirty(true);
    setIngesting(false);
  };

  // 2. Public GitHub Repo or PR URL Loader
  const handleLoadGitHub = async () => {
    if (!githubUrl.trim()) return;
    setIngesting(true);
    setIngestStatus("Indexing public GitHub repository AST…");
    setError(null);
    try {
      const data = await loadGitHubProject(githubUrl.trim());
      const keys = Object.keys(data.files).sort();
      setProjectName(
        `GitHub: ${data.repo}${data.pr_number ? ` #${data.pr_number}` : ""} (${data.total_files_indexed} .py files)`
      );
      setFiles(data.files);
      setActiveFile(keys[0] ?? "");
      if (data.diff) setDiff(data.diff);
      setIssue(
        data.pr_number
          ? `Evaluate GitHub PR #${data.pr_number} on ${data.repo}`
          : `Evaluate edit on ${data.repo} (${data.ast_summary.total_defined_symbols} symbols indexed)`
      );
      setCustomSteps([]);
      const topSym = data.top_high_fan_in_symbols[0];
      setIngestStatus(
        `Indexed ${data.total_files_indexed} .py files · ${data.ast_summary.cross_file_edges} AST edges` +
          (topSym ? ` · top symbol ${topSym.symbol} (${topSym.fan_in} callers)` : "")
      );
      setDirty(true);
    } catch (err: unknown) {
      setIngestStatus(err instanceof Error ? err.message : "Could not load GitHub project");
    } finally {
      setIngesting(false);
    }
  };

  // 3. Secondary Quick-Start: Real held-out SWE-agent issue snapshot
  const handleLoadSweIssue = (instId: string) => {
    const found = trajectories.find((t) => t.instance_id === instId);
    if (!found) return;
    const nodeWithDiff = found.nodes.find((n) => n.diff_excerpt.trim().length > 10) ?? found.nodes[0];
    setProjectName(`SWE-agent Snapshot: ${found.instance_id} (${found.repo})`);
    setIssue(`Held-out issue ${found.instance_id} on ${found.repo}: ${nodeWithDiff?.action_summary ?? ""}`);
    if (nodeWithDiff?.diff_excerpt) {
      setDiff(nodeWithDiff.diff_excerpt);
    }
    setCustomSteps([]);
    setIngestStatus(`Loaded real held-out SWE-agent issue ${found.instance_id}. Click Run Foresight.`);
    setDirty(true);
    setShowSweSamples(false);
  };

  const handleAppendFollowUp = async () => {
    if (!selectedNodeId || !followUpSummary.trim()) return;
    const next = [
      ...customSteps,
      {
        parent_node_id: selectedNodeId,
        action_summary: followUpSummary.trim(),
        proposed_diff: followUpDiff.trim() || diff,
      },
    ];
    setCustomSteps(next);
    setFollowUpSummary("");
    setFollowUpDiff("");
    await handleRunForesight(next);
  };

  // Layout for Live Multi-Branch Future Tree SVG
  const treeLayout = useMemo(() => {
    if (!result) return null;
    const laneMap: Record<string, number> = {
      root: 1,
      branch_1: 0,
      branch_2: 1,
      branch_3: 2,
    };
    const pos = new Map<string, { x: number; y: number; node: BranchTreeNode }>();
    const padX = 76;
    const colGap = 158;
    const rowGap = 92;
    const padY = 58;

    result.tree_nodes.forEach((n) => {
      const lane = laneMap[n.branch_id] ?? 1;
      pos.set(n.node_id, {
        x: padX + n.step_idx * colGap,
        y: padY + lane * rowGap,
        node: n,
      });
    });
    const maxStep = Math.max(2, ...result.tree_nodes.map((n) => n.step_idx));
    return {
      pos,
      width: Math.max(560, padX * 2 + maxStep * colGap + 40),
      height: 295,
    };
  }, [result]);

  const selectedNode = useMemo(
    () => result?.tree_nodes.find((n) => n.node_id === selectedNodeId) ?? null,
    [result, selectedNodeId]
  );

  const deltaMessage = useMemo(() => {
    if (!result) return null;
    const s = result.summary;
    const parts = [
      `Run #${runCount}`,
      `${result.elapsed_ms} ms`,
      `Branch 1: ${s.branch1_decision}`,
      `${s.backtracks} backtrack(s)`,
      `${s.estimated_tokens_saved.toLocaleString()} est. tokens saved`,
    ];
    if (prevSummary && prevSummary.branch1_decision !== s.branch1_decision) {
      parts.splice(2, 1, `Branch 1 flipped ${prevSummary.branch1_decision} → ${s.branch1_decision}`);
    }
    return parts.join("  ·  ");
  }, [result, prevSummary, runCount]);

  return (
    <div>
      {/* Real User-Project Ingestion Bar */}
      <section className="panel" style={{ marginBottom: 20, padding: 16 }}>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            marginBottom: 12,
          }}
        >
          <div>
            <div className="field-label" style={{ margin: 0 }}>
              Active Python Project
            </div>
            <div className="mono" style={{ fontSize: "0.86rem", color: "var(--ink-white)", marginTop: 2 }}>
              {projectName}
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            <label className="btn-primary" style={{ padding: "7px 14px", fontSize: "0.8rem" }}>
              Select Local Python Folder
              <input
                type="file"
                multiple
                webkitdirectory=""
                onChange={(e) => void handleFolderUpload(e)}
                hidden
              />
            </label>

            <button
              type="button"
              className="btn-secondary"
              onClick={() => setShowSweSamples((s) => !s)}
            >
              Or load a real SWE-bench issue ▾
            </button>
          </div>
        </div>

        {/* Public GitHub Repo / PR URL Input */}
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <input
            aria-label="Public GitHub repository or PR URL"
            type="url"
            className="text-input"
            style={{ flex: 1, minWidth: 260 }}
            placeholder="https://github.com/owner/repo  or  https://github.com/owner/repo/pull/123"
            value={githubUrl}
            onChange={(e) => setGithubUrl(e.target.value)}
          />
          <button
            type="button"
            className="btn-secondary"
            disabled={ingesting}
            onClick={() => void handleLoadGitHub()}
          >
            {ingesting ? "Indexing…" : "Load GitHub Repo / PR"}
          </button>
        </div>

        {showSweSamples && trajectories.length > 0 && (
          <div style={{ marginTop: 10, display: "flex", flexWrap: "wrap", gap: 8 }}>
            {trajectories.slice(0, 4).map((t) => (
              <button
                key={t.instance_id}
                type="button"
                className="file-tab"
                onClick={() => handleLoadSweIssue(t.instance_id)}
              >
                {t.instance_id} ({t.repo})
              </button>
            ))}
          </div>
        )}

        {ingestStatus && (
          <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)", marginTop: 8 }}>
            {ingestStatus}
          </div>
        )}
      </section>

      {/* Run Delta Bar */}
      {deltaMessage && (
        <div className="delta-bar" data-testid="run-delta-bar">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <span className="fremen-dot" />
            <span>{deltaMessage}</span>
          </span>
          {dirty && (
            <span className="dirty-pill">
              <span className="fremen-dot" /> Unsaved changes — click Run Foresight
            </span>
          )}
        </div>
      )}

      {/* 2-Column Workspace */}
      <div className="workspace-grid">
        {/* Left Column: Project Files, Diff, & Explicit Gate Sliders */}
        <section className="panel">
          <div className="field-group">
            <label htmlFor="issue-input" className="field-label">
              Task / Issue Description
            </label>
            <input
              id="issue-input"
              type="text"
              className="text-input"
              value={issue}
              onChange={(e) => {
                setIssue(e.target.value);
                markDirty();
              }}
            />
          </div>

          <div className="field-group">
            <span className="field-label">Project Python Files ({Object.keys(files).length})</span>
            <div className="file-tabs">
              {Object.keys(files)
                .slice(0, 12)
                .map((fname) => (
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
              aria-label="Project Python file editor"
              className="code-editor"
              rows={5}
              value={files[activeFile] ?? ""}
              onChange={(e) => {
                setFiles({ ...files, [activeFile]: e.target.value });
                markDirty();
              }}
            />
          </div>

          <div className="field-group">
            <label htmlFor="diff-editor" className="field-label">
              Proposed Unified Diff
            </label>
            <textarea
              id="diff-editor"
              className="code-editor"
              rows={7}
              value={diff}
              onChange={(e) => {
                setDiff(e.target.value);
                markDirty();
              }}
            />
          </div>

          <div className="slider-grid" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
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
                min={0.01}
                max={0.35}
                step={0.005}
                value={deltaVeto}
                onChange={(e) => {
                  setDeltaVeto(Number(e.target.value));
                  markDirty();
                }}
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
                min={0.002}
                max={0.2}
                step={0.002}
                value={sigmaFork}
                onChange={(e) => {
                  setSigmaFork(Number(e.target.value));
                  markDirty();
                }}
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
                onChange={(e) => {
                  setTokenBudget(Number(e.target.value));
                  markDirty();
                }}
              />
            </div>

            <div className="slider-box">
              <div className="slider-head">
                <label htmlFor="nmax-slider">Backtrack Cap (N_max)</label>
                <span className="mono" style={{ color: "var(--ink-white)" }}>
                  {nMax}
                </span>
              </div>
              <input
                id="nmax-slider"
                type="range"
                min={1}
                max={4}
                step={1}
                value={nMax}
                onChange={(e) => {
                  setNMax(Number(e.target.value));
                  markDirty();
                }}
              />
            </div>
          </div>

          <button
            type="button"
            className="btn-primary"
            style={{ width: "100%" }}
            disabled={loading}
            onClick={() => void handleRunForesight()}
          >
            {dirty && !loading && <span className="fremen-dot" />}
            <span>{loading ? "Running Foresight Tree…" : "Run Foresight"}</span>
          </button>
        </section>

        {/* Right Column: Live Multi-Branch Future Tree + Node Inspector + AST Call-Graph */}
        <section className="panel">
          {error && (
            <div className="verdict-banner veto" style={{ marginBottom: 14 }}>
              <span style={{ color: "var(--veto-red)", fontSize: "0.85rem" }}>{error}</span>
            </div>
          )}

          {!result ? (
            <div style={{ padding: "28px 12px", textAlign: "center" }}>
              <p style={{ margin: "0 0 8px", color: "var(--ink-white)", fontWeight: 500 }}>
                Ready to evaluate {Object.keys(files).length} Python files
              </p>
              <p style={{ margin: "0 0 18px", color: "var(--pencil-light)", fontSize: "0.86rem" }}>
                Click <strong>Run Foresight</strong> to build the live 3-branch lookahead tree
                (Direct Edit vs. Test-First Steered vs. Unsteered Drift Trap) using the real
                5-model PRM and Python AST call-graph.
              </p>
              <button
                type="button"
                className="btn-primary"
                onClick={() => void handleRunForesight()}
              >
                <span className="fremen-dot" />
                <span>Run Foresight</span>
              </button>
            </div>
          ) : (
            <>
              {/* Live 2D Multi-Branch Future Tree SVG */}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span className="field-label" style={{ margin: 0 }}>
                  Live 3-Branch Foresight Lookahead Tree
                </span>
                <span className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)" }}>
                  {result.model_source} · Recommended: {result.summary.recommended_branch}
                </span>
              </div>

              {treeLayout && (
                <div style={{ overflowX: "auto", marginBottom: 14 }}>
                  <svg
                    role="img"
                    aria-label="Live Multi-Branch Foresight Tree"
                    width={treeLayout.width}
                    height={treeLayout.height}
                    style={{
                      display: "block",
                      background: "#232428",
                      border: "1px solid var(--pencil-faint)",
                      borderRadius: 2,
                    }}
                  >
                    {/* Branch lane labels */}
                    <text x={14} y={24} fill="#b5bac1" fontSize="9.5" fontFamily="var(--font-mono)">
                      B1 · Your Edit ({result.summary.branch1_decision})
                    </text>
                    <text x={14} y={118} fill="#ffffff" fontSize="9.5" fontFamily="var(--font-mono)">
                      B2 · Test-First ({result.summary.branch2_decision})
                    </text>
                    <text x={14} y={212} fill="#ef4444" fontSize="9.5" fontFamily="var(--font-mono)">
                      B3 · Drift Trap ({result.summary.branch3_decision})
                    </text>

                    {/* Tree Edges */}
                    {result.tree_edges.map((e, idx) => {
                      const src = treeLayout.pos.get(e.source);
                      const dst = treeLayout.pos.get(e.target);
                      if (!src || !dst) return null;
                      const isBt = e.kind === "backtrack";
                      const isCut = e.kind === "cutoff_trap";
                      const midX = (src.x + dst.x) / 2;
                      const d = isBt
                        ? `M ${src.x} ${src.y + 12} Q ${midX} ${src.y + 48}, ${dst.x} ${dst.y + 12}`
                        : `M ${src.x} ${src.y} C ${midX} ${src.y}, ${midX} ${dst.y}, ${dst.x} ${dst.y}`;
                      return (
                        <path
                          key={`e-${idx}`}
                          d={d}
                          fill="none"
                          stroke={isCut || isBt ? "#ef4444" : e.kind === "blind_spot" ? "#80848e" : "#dbdee1"}
                          strokeWidth={isBt ? 1.3 : 1.8}
                          strokeDasharray={isCut || isBt ? "4 3" : e.kind === "blind_spot" ? "2 3" : undefined}
                        />
                      );
                    })}

                    {/* Interactive Tree Nodes */}
                    {Array.from(treeLayout.pos.values()).map(({ x, y, node }) => {
                      const isSel = node.node_id === selectedNodeId;
                      const isCut = node.branch_type === "cutoff_trap";
                      const stroke = isSel
                        ? "#1d6fff"
                        : isCut
                          ? "#ef4444"
                          : node.branch_type === "passing_path"
                            ? "#ffffff"
                            : "#80848e";
                      return (
                        <g
                          key={node.node_id}
                          transform={`translate(${x}, ${y})`}
                          onClick={() => setSelectedNodeId(node.node_id)}
                          style={{ cursor: "pointer" }}
                          data-testid={`branch-node-${node.node_id}`}
                        >
                          <circle
                            r={isSel ? 16 : 13}
                            fill="#2b2d31"
                            stroke={stroke}
                            strokeWidth={isSel ? 2.5 : 1.6}
                            strokeDasharray={isCut ? "3 2" : undefined}
                          />
                          {isSel && <circle cx={0} cy={-21} r={3} fill="#1d6fff" />}
                          <text y={3.5} textAnchor="middle" fill="#ffffff" fontSize="9.5" fontFamily="var(--font-mono)">
                            {Math.round(node.p_pass * 100)}
                          </text>
                          <text y={28} textAnchor="middle" fill="#b5bac1" fontSize="8.5" fontFamily="var(--font-mono)">
                            {node.gate_action}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
              )}

              {/* Selected Node Inspector */}
              {selectedNode && (
                <div className="verdict-banner" style={{ marginBottom: 14 }}>
                  <div className="verdict-head">
                    <div>
                      <strong className="mono" style={{ color: "var(--ink-white)" }}>
                        {selectedNode.node_id} · {selectedNode.branch_label}
                      </strong>
                      <div style={{ fontSize: "0.84rem", color: "var(--pencil-bright)", marginTop: 3 }}>
                        {selectedNode.action_summary}
                      </div>
                    </div>
                    <span className={`tag ${selectedNode.branch_type === "cutoff_trap" ? "veto" : "commit"}`}>
                      {selectedNode.gate_action}
                    </span>
                  </div>
                  <p style={{ margin: "8px 0 0", fontSize: "0.8rem", color: "var(--pencil-light)" }}>
                    {selectedNode.reason}
                  </p>

                  <div className="metric-grid-2x2">
                    <div className="metric-cell">
                      <div className="metric-cell-label">Test Survival (p_pass)</div>
                      <div className="metric-cell-val">{(selectedNode.p_pass * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-cell">
                      <div className="metric-cell-label">Regression Risk (p_reg)</div>
                      <div className="metric-cell-val">{(selectedNode.p_reg * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-cell">
                      <div className="metric-cell-label">AST Callers / Hygiene</div>
                      <div className="metric-cell-val">
                        {selectedNode.call_graph_fan_in} · {(selectedNode.q_hygiene * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div className="metric-cell">
                      <div className="metric-cell-label">σ / V_retry</div>
                      <div className="metric-cell-val">
                        ±{selectedNode.sigma.toFixed(3)} /{" "}
                        {selectedNode.v_retry !== null ? selectedNode.v_retry.toFixed(3) : "—"}
                      </div>
                    </div>
                  </div>

                  {selectedNode.backtrack_summary && (
                    <pre className="backtrack-box">{selectedNode.backtrack_summary}</pre>
                  )}

                  {/* Interactive Follow-Up Edit Appending */}
                  <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--pencil-faint)" }}>
                    <div className="field-label" style={{ marginBottom: 6 }}>
                      Grow Tree: Append Follow-Up Edit from {selectedNode.node_id}
                    </div>
                    <div style={{ display: "flex", gap: 8 }}>
                      <input
                        type="text"
                        className="text-input"
                        placeholder="Describe next step (e.g. Add null guard in cli/main.py)"
                        value={followUpSummary}
                        onChange={(e) => setFollowUpSummary(e.target.value)}
                      />
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => void handleAppendFollowUp()}
                        disabled={!followUpSummary.trim() || loading}
                      >
                        Append &amp; Run
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Compact AST Call-Graph Summary */}
              <div className="metric-cell">
                <div className="metric-cell-label">
                  Repo AST Call-Graph ({result.call_graph_fan_in} impacted callers · AST{" "}
                  {result.ast_parse_ok ? "VALID" : "SYNTAX ERROR"})
                </div>
                <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)", marginTop: 6 }}>
                  {result.caller_edges.length > 0
                    ? result.caller_edges
                        .slice(0, 6)
                        .map((e) => `${e.source} → ${e.target}:${e.symbol}()`)
                        .join("  ·  ")
                    : "No cross-file callers impacted for the edited symbol."}
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
};

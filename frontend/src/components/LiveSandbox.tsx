import React, { useMemo, useState } from "react";
import {
  generateLiveBranches,
  loadGitHubProject,
  runBranchForesight,
  type BranchForesightResponsePayload,
  type BranchTreeNode,
  type BYOKProvider,
  type CandidateDiffPayload,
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
  "diff --git a/tests/test_records.py b/tests/test_records.py",
  "--- /dev/null",
  "+++ b/tests/test_records.py",
  "@@ -0,0 +1,5 @@",
  "+from parser.records import parse_record",
  "+",
  "+def test_empty_record():",
  "+    assert parse_record('') == {}",
  "+    assert parse_record('   ') == {}",
].join("\n");

const PROVIDER_PLACEHOLDERS: Record<BYOKProvider, string> = {
  openai: "gpt-4o-mini",
  gemini: "gemini-2.0-flash",
  groq: "llama-3.3-70b-versatile",
  openrouter: "openai/gpt-4o-mini",
};

export const LiveSandbox: React.FC<LiveSandboxProps> = ({ trajectories }) => {
  const [mode, setMode] = useState<"compare" | "byok">("compare");
  const [projectName, setProjectName] = useState<string>(
    "Workspace (drop your folder or load GitHub repo)"
  );
  const [issue, setIssue] = useState<string>(
    "Handle empty whitespace strings in parse_record without breaking api/cli/worker callers."
  );
  const [files, setFiles] = useState<Record<string, string>>(DEFAULT_PROJECT_FILES);
  const [activeFile, setActiveFile] = useState<string>(Object.keys(DEFAULT_PROJECT_FILES)[0]);

  // Mode A: 1-3 real candidate patches (when 1 patch, backend runs real hunk/file ablation)
  const [patches, setPatches] = useState<CandidateDiffPayload[]>([
    { id: "branch_1", label: "Patch A", proposed_diff: DEFAULT_DIFF },
  ]);
  const [activePatchIdx, setActivePatchIdx] = useState<number>(0);

  // Mode B: BYOK state (strictly React in-memory state — NEVER persisted to localStorage)
  const [provider, setProvider] = useState<BYOKProvider>("openai");
  const [apiKey, setApiKey] = useState<string>("");
  const [modelName, setModelName] = useState<string>("");

  // Explicit gating controls (NO silent auto-debounce!)
  const [deltaVeto, setDeltaVeto] = useState<number>(0.1032);
  const [sigmaFork, setSigmaFork] = useState<number>(0.0253);
  const [tokenBudget, setTokenBudget] = useState<number>(40000);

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
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const markDirty = () => setDirty(true);

  const activePatch = patches[activePatchIdx] ?? patches[0];

  const updateActivePatchDiff = (val: string) => {
    setPatches((prev) =>
      prev.map((p, idx) => (idx === activePatchIdx ? { ...p, proposed_diff: val } : p))
    );
    markDirty();
  };

  const handleAddPatchTab = () => {
    if (patches.length >= 3) return;
    const letter = patches.length === 1 ? "B" : "C";
    const nextIdx = patches.length;
    setPatches((prev) => [
      ...prev,
      {
        id: `branch_${nextIdx + 1}`,
        label: `Patch ${letter}`,
        proposed_diff: prev[0]?.proposed_diff ?? "",
      },
    ]);
    setActivePatchIdx(nextIdx);
    markDirty();
  };

  const handleRemovePatchTab = (idxToRemove: number) => {
    if (patches.length <= 1) return;
    setPatches((prev) => prev.filter((_, i) => i !== idxToRemove));
    setActivePatchIdx((curr) => Math.max(0, curr >= idxToRemove ? curr - 1 : curr));
    markDirty();
  };

  const handleRunForesight = async () => {
    setLoading(true);
    setError(null);
    try {
      const nonEmptyPatches = patches.filter((p) => p.proposed_diff.trim().length > 0);
      if (nonEmptyPatches.length === 0) {
        throw new Error("Enter at least one unified diff before running Foresight.");
      }
      const res = await runBranchForesight({
        issue_description: issue,
        repo_files: files,
        proposed_diff: nonEmptyPatches[0].proposed_diff,
        candidates: nonEmptyPatches.length > 1 ? nonEmptyPatches : undefined,
        gating: {
          delta_veto: deltaVeto,
          sigma_fork: sigmaFork,
          token_budget: tokenBudget,
        },
        backtrack: {
          gamma_fail: 0.25,
          delta_hyst: 0.06,
          n_max: 2,
        },
      });
      if (result) setPrevSummary(result.summary);
      setResult(res);
      setRunCount((c) => c + 1);
      setDirty(false);
      setSelectedNodeId(res.summary.recommended_node_id ?? res.tree_nodes[1]?.node_id ?? "s0");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Branching evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateLiveBranches = async () => {
    if (!apiKey.trim()) {
      setError("Enter your provider API key to generate 3 live competing LLM branches.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await generateLiveBranches({
        provider,
        api_key: apiKey.trim(),
        model: modelName.trim() || undefined,
        issue_description: issue,
        repo_files: files,
        gating: {
          delta_veto: deltaVeto,
          sigma_fork: sigmaFork,
          token_budget: tokenBudget,
        },
      });
      if (result) setPrevSummary(result.summary);
      setResult(res);
      setRunCount((c) => c + 1);
      setDirty(false);
      setSelectedNodeId(res.summary.recommended_node_id ?? res.tree_nodes[1]?.node_id ?? "s0");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Live LLM branching failed");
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
    if (loadedDiff) {
      setPatches([{ id: "branch_1", label: "Patch A", proposed_diff: loadedDiff }]);
      setActivePatchIdx(0);
    }
    setIngestStatus(`Loaded ${keys.length} Python files locally (zero upload until Run Foresight).`);
    setDirty(true);
    setIngesting(false);
  };

  // 2. Public GitHub Repo or PR URL Loader (parallel server-side AST fetch)
  const handleLoadGitHub = async () => {
    if (!githubUrl.trim()) return;
    setIngesting(true);
    setIngestStatus("Indexing public GitHub repository AST in parallel…");
    setError(null);
    try {
      const data = await loadGitHubProject(githubUrl.trim());
      const keys = Object.keys(data.files).sort();
      setProjectName(
        `GitHub: ${data.repo}${data.pr_number ? ` #${data.pr_number}` : ""} (${data.total_files_indexed} .py files)`
      );
      setFiles(data.files);
      setActiveFile(keys[0] ?? "");
      if (data.diff) {
        setPatches([{ id: "branch_1", label: "PR Diff", proposed_diff: data.diff }]);
        setActivePatchIdx(0);
      }
      setIssue(
        data.pr_number
          ? `Evaluate GitHub PR #${data.pr_number} on ${data.repo}`
          : `Evaluate edit on ${data.repo} (${data.ast_summary.total_defined_symbols} symbols indexed)`
      );
      const topSym = data.top_high_fan_in_symbols[0];
      setIngestStatus(
        `Indexed ${data.total_files_indexed} .py files · ${data.ast_summary.cross_file_edges} import-qualified AST edges` +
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
      setPatches([{ id: "branch_1", label: "Patch A", proposed_diff: nodeWithDiff.diff_excerpt }]);
      setActivePatchIdx(0);
    }
    setIngestStatus(`Loaded real held-out SWE-agent issue ${found.instance_id}. Click Run Foresight.`);
    setDirty(true);
    setShowSweSamples(false);
  };

  const handleCopyDiff = async (node: BranchTreeNode) => {
    if (!node.unified_diff) return;
    try {
      await navigator.clipboard.writeText(node.unified_diff);
      setCopiedId(node.node_id);
      window.setTimeout(() => setCopiedId((curr) => (curr === node.node_id ? null : curr)), 1600);
    } catch {
      // Ignore clipboard permission errors in restricted contexts
    }
  };

  // Layout for Live Real Multi-Branch Tree SVG
  const treeLayout = useMemo(() => {
    if (!result) return null;
    const branchNodes = result.tree_nodes.filter((n) => n.branch_id !== "root");
    const uniqueBranchIds = Array.from(new Set(branchNodes.map((n) => n.branch_id)));
    const laneMap: Record<string, number> = {};
    uniqueBranchIds.forEach((bid, i) => {
      laneMap[bid] = i;
    });
    const rootLane = Math.max(0, (uniqueBranchIds.length - 1) / 2);

    const pos = new Map<string, { x: number; y: number; node: BranchTreeNode }>();
    const padX = 92;
    const colGap = 220;
    const rowGap = 86;
    const padY = 58;

    result.tree_nodes.forEach((n) => {
      const lane = n.branch_id === "root" ? rootLane : (laneMap[n.branch_id] ?? 0);
      pos.set(n.node_id, {
        x: padX + n.step_idx * colGap,
        y: padY + lane * rowGap,
        node: n,
      });
    });

    const maxStep = Math.max(1, ...result.tree_nodes.map((n) => n.step_idx));
    const lanes = Math.max(1, uniqueBranchIds.length);
    return {
      pos,
      uniqueBranchIds,
      branchNodes,
      width: Math.max(540, padX * 2 + maxStep * colGap + 150),
      height: Math.max(170, padY * 2 + (lanes - 1) * rowGap + 24),
    };
  }, [result]);

  const selectedNode = useMemo(
    () => result?.tree_nodes.find((n) => n.node_id === selectedNodeId) ?? null,
    [result, selectedNodeId]
  );

  const deltaMessage = useMemo(() => {
    if (!result) return null;
    const s = result.summary;
    const modeLabel =
      result.mode === "byok_live_llm"
        ? `BYOK ${result.provider ?? ""}${result.model ? ` (${result.model})` : ""}`
        : result.mode === "real_candidate_comparison"
          ? "Multi-Patch Comparison"
          : "Real Hunk Ablation";
    const parts = [
      `Run #${runCount}`,
      modeLabel,
      `${result.elapsed_ms} ms`,
      `${s.branch_count ?? 1} real branch(es)`,
      `Best: ${s.recommended_branch}`,
    ];
    if (prevSummary && prevSummary.branch1_decision !== s.branch1_decision) {
      parts.push(`B1 flipped ${prevSummary.branch1_decision} → ${s.branch1_decision}`);
    }
    return parts.join("  ·  ");
  }, [result, prevSummary, runCount]);

  return (
    <div>
      {/* Real User-Project Ingestion Bar */}
      <section className="panel" style={{ marginBottom: 16, padding: 16 }}>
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

      {/* 2-Mode Switcher: Mode A (Free Diff Comparison / Ablation) vs. Mode B (BYOK Live LLM) */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 10,
          marginBottom: 14,
        }}
      >
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            className={mode === "compare" ? "btn-primary" : "btn-secondary"}
            style={{ padding: "7px 14px", fontSize: "0.8rem" }}
            onClick={() => {
              setMode("compare");
              setError(null);
            }}
          >
            Compare Diffs (Free)
          </button>
          <button
            type="button"
            className={mode === "byok" ? "btn-primary" : "btn-secondary"}
            style={{ padding: "7px 14px", fontSize: "0.8rem" }}
            onClick={() => {
              setMode("byok");
              setError(null);
            }}
          >
            Live LLM Branching (BYOK)
          </button>
        </div>
        <span className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)" }}>
          100% real AST + PurePythonPRMEnsemble (Pre-Commit M_pre) · Zero synthetic branches
        </span>
      </div>

      {/* Run Delta Bar */}
      {deltaMessage && (
        <div className="delta-bar" data-testid="run-delta-bar">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <span className="fremen-dot" />
            <span>{deltaMessage}</span>
          </span>
          {dirty && (
            <span className="dirty-pill">
              <span className="fremen-dot" /> Unsaved changes — click{" "}
              {mode === "byok" ? "Generate & Prune" : "Run Foresight"}
            </span>
          )}
        </div>
      )}

      {/* 2-Column Workspace */}
      <div className="workspace-grid">
        {/* Left Column: Project Files, Mode A Patch Tabs OR Mode B BYOK Controls, & Gating Sliders */}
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

          {mode === "compare" ? (
            <div className="field-group">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: 6,
                }}
              >
                <label htmlFor="diff-editor" className="field-label" style={{ margin: 0 }}>
                  Candidate Unified Diffs ({patches.length}/3)
                </label>
                {patches.length < 3 && (
                  <button
                    type="button"
                    className="file-tab"
                    onClick={handleAddPatchTab}
                  >
                    + Add Patch {patches.length === 1 ? "B" : "C"}
                  </button>
                )}
              </div>

              <div className="file-tabs" style={{ marginBottom: 6 }}>
                {patches.map((p, idx) => (
                  <span key={p.id} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <button
                      type="button"
                      className={`file-tab ${activePatchIdx === idx ? "active" : ""}`}
                      onClick={() => setActivePatchIdx(idx)}
                    >
                      {p.label}
                    </button>
                    {patches.length > 1 && (
                      <button
                        type="button"
                        aria-label={`Remove ${p.label}`}
                        className="file-tab"
                        style={{ padding: "2px 6px" }}
                        onClick={() => handleRemovePatchTab(idx)}
                      >
                        ×
                      </button>
                    )}
                  </span>
                ))}
              </div>

              <textarea
                id="diff-editor"
                className="code-editor"
                rows={7}
                value={activePatch?.proposed_diff ?? ""}
                onChange={(e) => updateActivePatchDiff(e.target.value)}
              />
              <div className="mono" style={{ fontSize: "0.7rem", color: "var(--pencil-mid)", marginTop: 4 }}>
                {patches.length === 1
                  ? "Single multi-file/multi-hunk diff → runs deterministic real hunk/file ablation."
                  : `Comparing ${patches.length} real candidate patches side-by-side.`}
              </div>
            </div>
          ) : (
            <div className="field-group">
              <span className="field-label">BYOK LLM Provider (3 Live Competing Diffs)</span>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)",
                  gap: 8,
                  marginBottom: 8,
                }}
              >
                <select
                  aria-label="LLM provider"
                  className="text-input"
                  value={provider}
                  onChange={(e) => {
                    setProvider(e.target.value as BYOKProvider);
                    markDirty();
                  }}
                >
                  <option value="openai">OpenAI</option>
                  <option value="gemini">Gemini</option>
                  <option value="groq">Groq</option>
                  <option value="openrouter">OpenRouter</option>
                </select>
                <input
                  aria-label="Optional model name"
                  type="text"
                  className="text-input"
                  placeholder={`Model (default: ${PROVIDER_PLACEHOLDERS[provider]})`}
                  value={modelName}
                  onChange={(e) => {
                    setModelName(e.target.value);
                    markDirty();
                  }}
                />
              </div>
              <input
                aria-label="Provider API key"
                type="password"
                autoComplete="off"
                className="text-input"
                placeholder={`Paste your ${provider} API key`}
                value={apiKey}
                onChange={(e) => {
                  setApiKey(e.target.value);
                  markDirty();
                }}
              />
              <div className="mono" style={{ fontSize: "0.7rem", color: "var(--pencil-mid)", marginTop: 6 }}>
                Key stays in memory for this request only; never stored.
              </div>
            </div>
          )}

          <div className="slider-grid" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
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
                <label htmlFor="budget-slider">Budget</label>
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
          </div>

          {mode === "compare" ? (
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
          ) : (
            <button
              type="button"
              className="btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
              onClick={() => void handleGenerateLiveBranches()}
            >
              {!loading && <span className="fremen-dot" />}
              <span>
                {loading ? "Generating & Pruning 3 Live Branches…" : "Generate & Prune 3 Live Branches"}
              </span>
            </button>
          )}
        </section>

        {/* Right Column: Live Real Multi-Branch Tree + Selected Branch Diff & AST Inspector */}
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
                {mode === "compare"
                  ? "Click Run Foresight to evaluate real candidate diffs (or deterministic hunk/file ablations) with the import-qualified AST call-graph and 5-model Pre-Commit PRM."
                  : "Enter your LLM API key and click Generate & Prune 3 Live Branches to generate 3 competing patches and prune them live with Foresight."}
              </p>
              <button
                type="button"
                className="btn-primary"
                onClick={() =>
                  void (mode === "compare" ? handleRunForesight() : handleGenerateLiveBranches())
                }
              >
                <span className="fremen-dot" />
                <span>
                  {mode === "compare" ? "Run Foresight" : "Generate & Prune 3 Live Branches"}
                </span>
              </button>
            </div>
          ) : (
            <>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span className="field-label" style={{ margin: 0 }}>
                  Live Real-Diff Foresight Tree ({result.eval_stage ?? "Pre-Commit M_pre"})
                </span>
                <span className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)" }}>
                  Recommended: {result.summary.recommended_branch}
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
                    {/* Tree Edges */}
                    {result.tree_edges.map((e, idx) => {
                      const src = treeLayout.pos.get(e.source);
                      const dst = treeLayout.pos.get(e.target);
                      if (!src || !dst) return null;
                      const isBt = e.kind === "backtrack";
                      const isCut = e.kind === "cutoff_trap";
                      const midX = (src.x + dst.x) / 2;
                      const d = isBt
                        ? `M ${src.x} ${src.y + 12} Q ${midX} ${src.y + 42}, ${dst.x} ${dst.y + 12}`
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
                      const isRec = node.node_id === result.summary.recommended_node_id;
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
                          <text y={27} textAnchor="middle" fill="#b5bac1" fontSize="8.5" fontFamily="var(--font-mono)">
                            {node.gate_action}
                          </text>
                          {node.branch_id !== "root" && (
                            <text
                              x={24}
                              y={4}
                              fill={isCut ? "#ef4444" : isRec ? "#ffffff" : "#b5bac1"}
                              fontSize="10"
                              fontFamily="var(--font-mono)"
                            >
                              {node.branch_label.slice(0, 32)}
                              {isRec ? " ★" : ""}
                            </text>
                          )}
                        </g>
                      );
                    })}
                  </svg>
                </div>
              )}

              {/* Selected Branch Inspector (Real PRM Scores + Actual Unified Diff + AST Edges) */}
              {selectedNode && (
                <div className="verdict-banner" style={{ marginBottom: 14 }}>
                  <div className="verdict-head">
                    <div>
                      <strong className="mono" style={{ color: "var(--ink-white)" }}>
                        {selectedNode.node_id} · {selectedNode.branch_label}
                      </strong>
                      <div style={{ fontSize: "0.82rem", color: "var(--pencil-bright)", marginTop: 3 }}>
                        {selectedNode.action_summary}
                      </div>
                      {selectedNode.rationale && (
                        <div style={{ fontSize: "0.76rem", color: "var(--pencil-mid)", marginTop: 2 }}>
                          {selectedNode.rationale}
                        </div>
                      )}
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
                      <div className="metric-cell-label">AST Callers / Diff Lines</div>
                      <div className="metric-cell-val">
                        {selectedNode.call_graph_fan_in} · {selectedNode.source_diff_lines}src /{" "}
                        {selectedNode.test_diff_lines}tst
                      </div>
                    </div>
                    <div className="metric-cell">
                      <div className="metric-cell-label">V_pre / σ (5-model)</div>
                      <div className="metric-cell-val">
                        {selectedNode.value_pre.toFixed(3)} · ±{selectedNode.sigma.toFixed(3)}
                      </div>
                    </div>
                  </div>

                  {selectedNode.unified_diff && (
                    <div style={{ marginTop: 10 }}>
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          marginBottom: 4,
                        }}
                      >
                        <span className="field-label" style={{ margin: 0 }}>
                          Branch Unified Diff ({selectedNode.ast_parse_ok ? "AST VALID" : "SYNTAX ERROR"})
                        </span>
                        <button
                          type="button"
                          className="file-tab"
                          onClick={() => void handleCopyDiff(selectedNode)}
                        >
                          {copiedId === selectedNode.node_id ? "Copied" : "Copy Diff"}
                        </button>
                      </div>
                      <pre
                        className="backtrack-box"
                        style={{ maxHeight: 190, overflow: "auto", margin: 0 }}
                      >
                        {selectedNode.unified_diff}
                      </pre>
                    </div>
                  )}

                  {selectedNode.backtrack_summary && (
                    <pre className="backtrack-box" style={{ marginTop: 10 }}>
                      {selectedNode.backtrack_summary}
                    </pre>
                  )}
                </div>
              )}

              {/* Import-Qualified AST Call-Graph Summary for Selected Branch */}
              <div className="metric-cell">
                <div className="metric-cell-label">
                  Import-Qualified AST Call-Graph (
                  {selectedNode?.call_graph_fan_in ?? result.call_graph_fan_in} impacted callers · AST{" "}
                  {(selectedNode?.ast_parse_ok ?? result.ast_parse_ok) ? "VALID" : "SYNTAX ERROR"})
                </div>
                <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)", marginTop: 6 }}>
                  {(selectedNode?.caller_edges ?? result.caller_edges).length > 0
                    ? (selectedNode?.caller_edges ?? result.caller_edges)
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

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  generateLiveBranches,
  indexRepoFiles,
  loadGitHubProject,
  runBranchForesight,
  type BranchForesightResponsePayload,
  type BranchTreeNode,
  type BYOKProvider,
  type CandidateDiffPayload,
  type RiskySymbolEntry,
  type TrajectoryTree,
} from "../api/client";
import { DetailsPanel } from "./DetailsPanel";
import { resolvePrimaryNode, VerdictBox } from "./VerdictBox";

interface LiveSandboxProps {
  trajectories: TrajectoryTree[];
  calibratedThresholds?: { delta_veto: number; sigma_fork: number } | null;
}

type GatingPreset = "strict" | "calibrated" | "permissive";

const FALLBACK_CALIBRATED = { delta_veto: 0.05048, sigma_fork: 0.01154 };

const GATING_PRESETS: Record<GatingPreset, { label: string; delta_veto: number; sigma_fork: number }> = {
  strict: { label: "Strict", delta_veto: 0.03, sigma_fork: 0.008 },
  calibrated: { label: "Calibrated", ...FALLBACK_CALIBRATED },
  permissive: { label: "Permissive", delta_veto: 0.14, sigma_fork: 0.035 },
};

export function formatUserError(rawMessage: string, status?: number): string {
  const msg = (rawMessage || "").trim();
  const lower = msg.toLowerCase();

  if (msg === "empty_url") {
    return "Enter a GitHub repository or pull request URL (for example, https://github.com/owner/repo/pull/123).";
  }
  if (
    msg === "non_github_url" ||
    lower.includes("valid public github") ||
    lower.includes("disallowed host")
  ) {
    return "Only public github.com repository or pull request URLs are supported.";
  }
  if (
    msg === "bad_byok_key" ||
    status === 401 ||
    lower.includes("api key") ||
    lower.includes("invalid key") ||
    lower.includes("unauthorized") ||
    lower.includes("authentication") ||
    lower.includes("control characters")
  ) {
    return "API key is missing or invalid. Enter a valid key for the selected provider and try again.";
  }
  if (status === 403 || status === 429 || /rate[- ]?limit/.test(lower)) {
    return "GitHub API rate limit reached. Wait a few minutes or paste a diff directly below.";
  }
  if (
    status === 404 ||
    lower.includes("not found") ||
    lower.includes("private") ||
    lower.includes("unreachable")
  ) {
    return "Repository or pull request not found (it may be private or deleted). Check the URL or paste a diff directly.";
  }
  if (
    status === 413 ||
    lower.includes("too large") ||
    lower.includes("exceeds maximum")
  ) {
    return "Diff or repository payload is too large (400 KB limit). Trim the diff to the changed Python files and try again.";
  }
  if (
    msg === "no_python_files" ||
    lower.includes("no readable python") ||
    lower.includes("no python")
  ) {
    return "No Python (.py) files were found in this diff. Foresight currently analyzes Python code changes.";
  }
  if (
    msg === "empty_input" ||
    lower.includes("provide at least one unified diff") ||
    lower.includes("enter at least one unified diff")
  ) {
    return "Load code in Step 1 and provide a Python unified diff in Step 2 to run Foresight.";
  }
  if (
    msg === "malformed_diff" ||
    lower.includes("parse the diff") ||
    lower.includes("unified diff format")
  ) {
    return "Could not parse the diff format. Paste a standard unified diff (--- / +++ / @@) or edit the code directly.";
  }
  if (
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("network error") ||
    lower.includes("load failed")
  ) {
    return "Network error while contacting the API. Check your connection and try again.";
  }
  if (
    status === 504 ||
    lower.includes("timeout") ||
    lower.includes("timed out") ||
    lower.includes("aborterror")
  ) {
    return "The server took too long to respond (cold start or timeout). Wait a moment and try again.";
  }
  return "Unable to complete the request. Check your inputs and try again.";
}

function validateDiffInput(diffText: string): "no_python_files" | "malformed_diff" | null {
  const hasDiffHeaders = /(^|\n)(diff --git |--- |\+\+\+ |@@ )/m.test(diffText);
  if (!hasDiffHeaders) {
    return "malformed_diff";
  }
  const paths: string[] = [];
  for (const line of diffText.split(/\r?\n/)) {
    if (line.startsWith("+++ ")) {
      const p = line.slice(4).trim().replace(/^b\//, "");
      if (p && p !== "/dev/null") paths.push(p);
    } else if (line.startsWith("diff --git ")) {
      const parts = line.split(/\s+/);
      if (parts[3]) paths.push(parts[3].replace(/^b\//, ""));
    }
  }
  if (paths.length > 0 && !paths.some((p) => p.endsWith(".py"))) {
    return "no_python_files";
  }
  return null;
}

const PROVIDER_PLACEHOLDERS: Record<BYOKProvider, string> = {
  openai: "gpt-4o-mini",
  gemini: "gemini-2.0-flash",
  groq: "llama-3.3-70b-versatile",
  openrouter: "openai/gpt-4o-mini",
};

type Step1Source = "github" | "folder" | "swebench";

interface WebkitEntryLike {
  isFile: boolean;
  isDirectory: boolean;
  fullPath?: string;
  file?: (cb: (f: File) => void) => void;
  createReader?: () => { readEntries: (cb: (entries: WebkitEntryLike[]) => void) => void };
}

function buildFilesFromDiff(diffText: string, repo: string): Record<string, string> {
  const paths: string[] = [];
  for (const line of diffText.split(/\r?\n/)) {
    if (line.startsWith("+++ ")) {
      const p = line.slice(4).trim().replace(/^b\//, "");
      if (p && p !== "/dev/null" && p.endsWith(".py") && !paths.includes(p)) {
        paths.push(p);
      }
    } else if (line.startsWith("diff --git ")) {
      const parts = line.split(/\s+/);
      const p = parts[3]?.replace(/^b\//, "");
      if (p && p.endsWith(".py") && !paths.includes(p)) {
        paths.push(p);
      }
    }
  }
  const out: Record<string, string> = {};
  for (const p of paths.slice(0, 8)) {
    out[p] = `# Recorded SWE-bench snapshot for ${p}\n`;
  }
  if (Object.keys(out).length === 0) {
    const safeRepo = (repo || "swe-bench").replace(/[^A-Za-z0-9_.-]+/g, "_");
    out[`${safeRepo}/recorded_snapshot.py`] = "# Recorded SWE-bench snapshot (diff excerpt loaded)\n";
  }
  return out;
}

async function readAllDirectoryEntries(
  reader: NonNullable<WebkitEntryLike["createReader"]> extends () => infer R ? R : never
): Promise<WebkitEntryLike[]> {
  const all: WebkitEntryLike[] = [];
  while (true) {
    const batch = await new Promise<WebkitEntryLike[]>((resolve) => reader.readEntries(resolve));
    if (!batch.length) break;
    all.push(...batch);
  }
  return all;
}

async function collectEntryFiles(entry: WebkitEntryLike): Promise<Array<{ relPath: string; file: File }>> {
  if (entry.isFile && entry.file) {
    const f = await new Promise<File>((resolve) => entry.file!(resolve));
    const rel = (entry.fullPath || f.name).replace(/^\/+/, "");
    return [{ relPath: rel, file: f }];
  }
  if (entry.isDirectory && entry.createReader) {
    const entries = await readAllDirectoryEntries(entry.createReader());
    const nested = await Promise.all(entries.map((child) => collectEntryFiles(child)));
    return nested.flat();
  }
  return [];
}

export const LiveSandbox: React.FC<LiveSandboxProps> = ({ trajectories, calibratedThresholds }) => {
  const [step1Source, setStep1Source] = useState<Step1Source>("github");
  const [mode, setMode] = useState<"compare" | "byok">("compare");
  const [projectName, setProjectName] = useState<string>("");
  const [issue, setIssue] = useState<string>("");
  const [files, setFiles] = useState<Record<string, string>>({});
  const [activeFile, setActiveFile] = useState<string>("");
  const [riskySymbols, setRiskySymbols] = useState<RiskySymbolEntry[]>([]);
  const [selectedSweId, setSelectedSweId] = useState<string>("");
  const [isDraggingFolder, setIsDraggingFolder] = useState<boolean>(false);

  // Mode A: 1-3 real candidate patches (when 1 patch, backend runs real hunk/file ablation)
  const [patches, setPatches] = useState<CandidateDiffPayload[]>([
    { id: "branch_1", label: "Patch A", proposed_diff: "" },
  ]);
  const [activePatchIdx, setActivePatchIdx] = useState<number>(0);

  // Mode B: BYOK state (strictly React in-memory state — NEVER persisted to localStorage)
  const [provider, setProvider] = useState<BYOKProvider>("openai");
  const [apiKey, setApiKey] = useState<string>("");
  const [modelName, setModelName] = useState<string>("");

  // Plain-English Gating Mode + Collapsible Advanced Thresholds
  const presets = useMemo<Record<GatingPreset, { label: string; delta_veto: number; sigma_fork: number }>>(
    () => ({
      ...GATING_PRESETS,
      calibrated: {
        label: "Calibrated",
        delta_veto: calibratedThresholds?.delta_veto ?? FALLBACK_CALIBRATED.delta_veto,
        sigma_fork: calibratedThresholds?.sigma_fork ?? FALLBACK_CALIBRATED.sigma_fork,
      },
    }),
    [calibratedThresholds]
  );

  const [gatingPreset, setGatingPreset] = useState<GatingPreset>("calibrated");
  const [deltaVeto, setDeltaVeto] = useState<number>(presets.calibrated.delta_veto);
  const [sigmaFork, setSigmaFork] = useState<number>(presets.calibrated.sigma_fork);
  const [tokenBudget, setTokenBudget] = useState<number>(40000);
  const hasManualThresholdEditRef = useRef<boolean>(false);

  useEffect(() => {
    if (calibratedThresholds && gatingPreset === "calibrated" && !hasManualThresholdEditRef.current) {
      setDeltaVeto(calibratedThresholds.delta_veto);
      setSigmaFork(calibratedThresholds.sigma_fork);
    }
  }, [calibratedThresholds, gatingPreset]);

  // Ingestion state
  const [githubUrl, setGithubUrl] = useState<string>("");
  const [githubError, setGithubError] = useState<string | null>(null);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const [ingesting, setIngesting] = useState<boolean>(false);

  // Branching execution state + Run Delta tracking
  const [result, setResult] = useState<BranchForesightResponsePayload | null>(null);
  const [prevSummary, setPrevSummary] = useState<BranchForesightResponsePayload["summary"] | null>(null);
  const [runCount, setRunCount] = useState<number>(0);
  const [dirty, setDirty] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Tactile hover highlighting for Live 2D AST Call-Graph SVG
  const [hoveredFile, setHoveredFile] = useState<string | null>(null);
  const [hoveredEdgeIdx, setHoveredEdgeIdx] = useState<number | null>(null);

  const markDirty = () => setDirty(true);
  const activePatch = patches[activePatchIdx] ?? patches[0];
  const fileKeys = useMemo(() => Object.keys(files).sort(), [files]);
  const hasCode = fileKeys.length > 0;
  const hasDiff = patches.some((p) => p.proposed_diff.trim().length > 0);
  const activeStep: 1 | 2 | 3 = result !== null ? 3 : !hasCode ? 1 : mode === "byok" || hasDiff ? 3 : 2;
  const runDisabled = loading || ingesting || !hasCode || (mode === "compare" && !hasDiff);
  const runDisabledReason =
    !loading && !ingesting
      ? !hasCode
        ? "Load code in Step 1 first."
        : mode === "compare" && !hasDiff
          ? "Paste a diff in Step 2 to run."
          : null
      : null;

  const applyGatingPreset = (preset: GatingPreset) => {
    hasManualThresholdEditRef.current = false;
    setGatingPreset(preset);
    setDeltaVeto(presets[preset].delta_veto);
    setSigmaFork(presets[preset].sigma_fork);
    markDirty();
  };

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

  const handleTestRiskySymbol = (entry: RiskySymbolEntry) => {
    const src = files[entry.file] ?? "";
    const lines = src.split("\n");
    const defLineIdx = Math.max(
      0,
      lines.findIndex((ln) => ln.includes(`def ${entry.symbol}`) || ln.includes(`class ${entry.symbol}`))
    );
    const contextLines = lines.slice(defLineIdx, defLineIdx + 3);
    const seededDiff = [
      `diff --git a/${entry.file} b/${entry.file}`,
      `--- a/${entry.file}`,
      `+++ b/${entry.file}`,
      `@@ -${defLineIdx + 1},${Math.max(1, contextLines.length)} +${defLineIdx + 1},${Math.max(1, contextLines.length) + 1} @@`,
      ...contextLines.map((ln) => ` ${ln}`),
      `+    # Guard edge case in ${entry.symbol}`,
    ].join("\n");
    setPatches((prev) =>
      prev.map((p, i) => (i === activePatchIdx ? { ...p, proposed_diff: seededDiff } : p))
    );
    setIssue(`Safely update ${entry.symbol} in ${entry.file} (${entry.caller_count} caller files)`);
    setError(null);
    markDirty();
  };

  const executeForesight = async (runFn: () => Promise<BranchForesightResponsePayload>) => {
    setLoading(true);
    setError(null);
    try {
      const res = await runFn();
      if (result) setPrevSummary(result.summary);
      setResult(res);
      setRunCount((c) => c + 1);
      setDirty(false);
      setSelectedNodeId(res.summary.recommended_node_id ?? res.tree_nodes[1]?.node_id ?? "s0");
    } catch (err: unknown) {
      const status = err instanceof ApiError ? err.status : undefined;
      setError(formatUserError(err instanceof Error ? err.message : "", status));
    } finally {
      setLoading(false);
    }
  };

  const handleRunForesight = async () => {
    setError(null);
    const nonEmptyPatches = patches.filter((p) => p.proposed_diff.trim().length > 0);
    if (Object.keys(files).length === 0 || nonEmptyPatches.length === 0) {
      setError(formatUserError("empty_input"));
      return;
    }
    if (!projectName.startsWith("SWE-bench:")) {
      const combinedDiff = nonEmptyPatches.map((p) => p.proposed_diff).join("\n");
      const diffProblem = validateDiffInput(combinedDiff);
      if (diffProblem) {
        setError(formatUserError(diffProblem));
        return;
      }
    }
    await executeForesight(() =>
      runBranchForesight({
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
      })
    );
  };

  const handleGenerateLiveBranches = async () => {
    if (!apiKey.trim() || apiKey.trim().length < 8) {
      setError(formatUserError("bad_byok_key"));
      return;
    }
    await executeForesight(() =>
      generateLiveBranches({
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
      })
    );
  };

  // 1. Local Python Folder Upload + Instant Blast-Radius X-Ray via POST /api/index-repo
  const ingestFolderEntries = async (entries: Array<{ relPath: string; file: File }>) => {
    if (!entries.length) return;
    setIngesting(true);
    setError(null);
    setGithubError(null);
    setIngestStatus("Reading local Python folder & computing Blast-Radius X-Ray…");
    const loaded: Record<string, string> = {};
    let loadedDiff = "";
    let totalBytes = 0;

    for (const item of entries) {
      const rel = item.relPath.replace(/^[^/]+\//, "");
      if (rel.includes("node_modules") || rel.includes(".venv") || rel.includes("__pycache__")) {
        continue;
      }
      if ((rel.endsWith(".diff") || rel.endsWith(".patch")) && !loadedDiff && item.file.size < 140000) {
        loadedDiff = await item.file.text();
        continue;
      }
      if (!rel.endsWith(".py") || Object.keys(loaded).length >= 40) continue;
      if (item.file.size > 45000 || totalBytes + item.file.size > 380000) continue;
      const text = await item.file.text();
      loaded[rel] = text;
      totalBytes += item.file.size;
    }

    const keys = Object.keys(loaded).sort();
    if (!keys.length) {
      setIngestStatus("No .py files found in the selected folder (limit 40 files / 380 KB).");
      setIngesting(false);
      return;
    }

    const rootFolder = (entries[0].relPath || "local-project").split("/")[0];
    setProjectName(`${rootFolder} (${keys.length} .py files)`);
    setFiles(loaded);
    setActiveFile("");
    setSelectedSweId("");
    setResult(null);
    setSelectedNodeId(null);
    setPatches([{ id: "branch_1", label: "Patch A", proposed_diff: loadedDiff }]);
    setActivePatchIdx(0);

    try {
      const xray = await indexRepoFiles(loaded);
      setRiskySymbols(xray.top_risky_symbols);
      setIngestStatus(
        `Indexed ${xray.files_indexed} .py files · ${xray.ast_summary.cross_file_edges} import-qualified AST edges.`
      );
    } catch {
      setRiskySymbols([]);
      setIngestStatus(`Loaded ${keys.length} Python files locally.`);
    }
    setDirty(true);
    setIngesting(false);
  };

  const handleFolderUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || !fileList.length) return;
    const entries = Array.from(fileList).map((f) => ({
      relPath: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name,
      file: f,
    }));
    await ingestFolderEntries(entries);
  };

  const handleFolderDrop = async (e: React.DragEvent<HTMLElement>) => {
    e.preventDefault();
    setIsDraggingFolder(false);
    const items = Array.from(e.dataTransfer.items ?? []);
    const webkitEntries = items
      .map(
        (item) =>
          (item.webkitGetAsEntry?.() as unknown as WebkitEntryLike | null | undefined) ?? null
      )
      .filter((entry): entry is WebkitEntryLike => entry !== null);

    if (webkitEntries.length > 0) {
      const collected = (await Promise.all(webkitEntries.map((entry) => collectEntryFiles(entry)))).flat();
      await ingestFolderEntries(collected);
      return;
    }

    const droppedFiles = Array.from(e.dataTransfer.files ?? []).map((f) => ({
      relPath: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name,
      file: f,
    }));
    await ingestFolderEntries(droppedFiles);
  };

  // 2. Public GitHub Repo or PR URL Loader + Instant Blast-Radius X-Ray
  const handleLoadGitHub = async () => {
    const trimmed = githubUrl.trim();
    if (!trimmed) {
      setGithubError(formatUserError("empty_url"));
      return;
    }
    let parsedUrl: URL | null = null;
    try {
      parsedUrl = new URL(trimmed);
    } catch {
      parsedUrl = null;
    }
    const host = parsedUrl?.hostname.toLowerCase() ?? "";
    if (!parsedUrl || (host !== "github.com" && host !== "www.github.com")) {
      setGithubError(formatUserError("non_github_url"));
      return;
    }

    setIngesting(true);
    setGithubError(null);
    setIngestStatus("Indexing public GitHub repository AST in parallel…");
    setError(null);
    try {
      const data = await loadGitHubProject(trimmed);
      setProjectName(
        `${data.repo}${data.pr_number ? ` #${data.pr_number}` : ""} (${data.total_files_indexed} .py)`
      );
      setFiles(data.files);
      setActiveFile("");
      setSelectedSweId("");
      setResult(null);
      setSelectedNodeId(null);
      setPatches([{ id: "branch_1", label: data.diff ? "PR Diff" : "Patch A", proposed_diff: data.diff || "" }]);
      setActivePatchIdx(0);
      setIssue(
        data.pr_number ? `Evaluate GitHub PR #${data.pr_number} on ${data.repo}` : ""
      );
      setRiskySymbols(data.top_risky_symbols ?? []);
      setIngestStatus(
        `Indexed ${data.total_files_indexed} .py files · ${data.ast_summary.cross_file_edges} import-qualified AST edges`
      );
      setDirty(true);
    } catch (err: unknown) {
      const status = err instanceof ApiError ? err.status : undefined;
      setIngestStatus(null);
      setGithubError(formatUserError(err instanceof Error ? err.message : "", status));
    } finally {
      setIngesting(false);
    }
  };

  // 3. Recorded SWE-bench case loader (clears stale X-Ray symbols & sets clean file entry from diff)
  const handleLoadSweIssue = (instId: string) => {
    setSelectedSweId(instId);
    if (!instId) return;
    const found = trajectories.find((t) => t.instance_id === instId);
    if (!found) return;
    const nodeWithDiff = found.nodes.find((n) => n.diff_excerpt.trim().length > 10) ?? found.nodes[0];
    const diffText = nodeWithDiff?.diff_excerpt ?? "";
    setProjectName(`SWE-bench: ${found.instance_id}`);
    setFiles(buildFilesFromDiff(diffText, found.repo));
    setActiveFile("");
    setRiskySymbols([]);
    setResult(null);
    setSelectedNodeId(null);
    setError(null);
    setGithubError(null);
    setIssue(`Recorded SWE-bench case ${found.instance_id} (${found.repo}): ${nodeWithDiff?.action_summary ?? ""}`);
    setPatches([{ id: "branch_1", label: "Patch A", proposed_diff: diffText }]);
    setActivePatchIdx(0);
    setIngestStatus(`Loaded recorded SWE-bench case ${found.instance_id} (not a live repo index).`);
    setDirty(true);
  };

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((curr) => (curr === key ? null : curr)), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleCopyPRCheck = (node: BranchTreeNode) => {
    const callersList =
      node.impacted_files.length > 0 ? node.impacted_files.slice(0, 6).join(", ") : "none";
    const md = [
      "### Foresight Engine Pre-Commit Check",
      `- **Verdict:** \`${node.gate_action}\` (\`${node.branch_label}\`)`,
      `- **Predicted Test Survival (\`p_pass\`):** \`${(node.p_pass * 100).toFixed(1)}%\` | **Regression Risk (\`p_reg\`):** \`${(node.p_reg * 100).toFixed(1)}%\` | **Uncertainty (\`σ\`):** \`±${node.sigma.toFixed(3)}\``,
      `- **AST Blast Radius:** \`${node.call_graph_fan_in}\` caller file(s) (${callersList}) | **Diff:** \`+${node.source_diff_lines} src / +${node.test_diff_lines} test lines\``,
      `- **Rationale:** ${node.reason}`,
    ].join("\n");
    void copyText(`pr-${node.node_id}`, md);
  };

  // Layout for Full-Width Centerpiece Live Branching Tree SVG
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
    const padX = 110;
    const colGap = 280;
    const rowGap = 78;
    const padY = 52;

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
      width: Math.max(780, padX * 2 + maxStep * colGap + 240),
      height: Math.max(150, padY * 2 + (lanes - 1) * rowGap + 22),
    };
  }, [result]);

  const selectedNode = useMemo(
    () => result?.tree_nodes.find((n) => n.node_id === selectedNodeId) ?? null,
    [result, selectedNodeId]
  );

  // Tactile Live AST Call-Graph SVG data for selected branch
  const astGraphData = useMemo(() => {
    const edges = selectedNode?.caller_edges ?? result?.caller_edges ?? [];
    const targets = Array.from(
      new Set(
        edges.length > 0
          ? edges.map((e) => e.target)
          : (selectedNode?.modified_files ?? result?.modified_files ?? [])
      )
    ).slice(0, 4);
    const callers = Array.from(new Set(edges.map((e) => e.source))).slice(0, 6);
    const rows = Math.max(1, targets.length, callers.length);
    const height = Math.max(116, rows * 38 + 26);
    return { edges: edges.slice(0, 12), targets, callers, height };
  }, [result, selectedNode]);

  const deltaMessage = useMemo(() => {
    if (!result) return null;
    const s = result.summary;
    const modeLabel =
      result.mode === "byok_live_llm"
        ? `BYOK ${result.provider ?? ""}${result.model ? ` (${result.model})` : ""}`
        : result.mode === "real_candidate_comparison"
          ? "Multi-Patch"
          : "Hunk Ablation";
    const parts = [
      `Run #${runCount}`,
      modeLabel,
      `${result.elapsed_ms} ms`,
      `${s.branch_count ?? 1} branch(es) evaluated`,
      `Recommended: ${s.recommended_branch}`,
    ];
    if (prevSummary && prevSummary.branch1_decision !== s.branch1_decision) {
      parts.push(`B1: ${prevSummary.branch1_decision} → ${s.branch1_decision}`);
    }
    return parts.join("  ·  ");
  }, [result, prevSummary, runCount]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Slim 3-Step Indicator */}
      <nav
        data-testid="step-indicator"
        aria-label="Foresight workflow steps"
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
          gap: 8,
        }}
      >
        {[
          { num: 1 as const, label: "1 Load code" },
          { num: 2 as const, label: "2 Add the change" },
          { num: 3 as const, label: "3 Run" },
        ].map((step) => {
          const isActive = activeStep === step.num;
          const isCompleted = activeStep > step.num || (step.num === 3 && result !== null);
          return (
            <div
              key={step.num}
              data-active={isActive ? "true" : "false"}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                padding: "8px 12px",
                background: isActive ? "var(--bg-elevated)" : "var(--bg-surface)",
                border: isActive ? "1px solid var(--ink-white)" : "1px solid var(--pencil-faint)",
                borderRadius: 2,
                fontSize: "0.84rem",
                fontWeight: isActive ? 600 : 500,
                color: isActive
                  ? "var(--ink-white)"
                  : isCompleted
                    ? "var(--pencil-bright)"
                    : "var(--pencil-mid)",
              }}
            >
              {isActive && <span className="fremen-dot" />}
              <span>{step.label}</span>
            </div>
          );
        })}
      </nav>

      {/* Step 1 — Load code */}
      <section className="panel" aria-label="Step 1: Load code">
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 8,
            flexWrap: "wrap",
            marginBottom: 10,
          }}
        >
          <span className="field-label" style={{ margin: 0 }}>
            1. Load code
          </span>
          {hasCode && (
            <span className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)" }}>
              {projectName}
            </span>
          )}
        </div>

        <div className="segment-toggle" role="group" aria-label="Code source" style={{ marginBottom: 10 }}>
          {(
            [
              { key: "github", label: "GitHub PR or repo URL" },
              { key: "folder", label: "Drop a Python folder" },
              { key: "swebench", label: "Recorded SWE-bench case" },
            ] as Array<{ key: Step1Source; label: string }>
          ).map((opt) => (
            <button
              key={opt.key}
              type="button"
              className={`segment-btn ${step1Source === opt.key ? "active" : ""}`}
              onClick={() => setStep1Source(opt.key)}
            >
              {step1Source === opt.key && <span className="fremen-dot" />}
              <span>{opt.label}</span>
            </button>
          ))}
        </div>

        {step1Source === "github" && (
          <div>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <input
                aria-label="Public GitHub repository or PR URL"
                type="url"
                className="text-input"
                style={{ flex: "1 1 260px", minWidth: 0 }}
                placeholder="https://github.com/owner/repo or /pull/123"
                value={githubUrl}
                onChange={(e) => {
                  setGithubUrl(e.target.value);
                  if (githubError) setGithubError(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleLoadGitHub();
                  }
                }}
              />
              <button
                type="button"
                className="btn-secondary"
                disabled={ingesting || loading}
                onClick={() => void handleLoadGitHub()}
              >
                {ingesting ? "Loading…" : "Load"}
              </button>
            </div>
            {githubError && (
              <div
                className="error-banner"
                role="alert"
                data-testid="github-error"
                style={{ marginTop: 8, marginBottom: 0 }}
              >
                {githubError}
              </div>
            )}
          </div>
        )}

        {step1Source === "folder" && (
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingFolder(true);
            }}
            onDragLeave={() => setIsDraggingFolder(false)}
            onDrop={(e) => void handleFolderDrop(e)}
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
              padding: "12px 14px",
              background: isDraggingFolder ? "var(--bg-elevated)" : "var(--bg-input)",
              border: `1px dashed ${isDraggingFolder ? "var(--ink-white)" : "var(--pencil-line)"}`,
              borderRadius: 2,
              cursor: "pointer",
            }}
          >
            <div style={{ fontSize: "0.84rem", color: "var(--ink-body)" }}>
              Drop a Python folder here or click to browse
              <span className="mono" style={{ display: "block", fontSize: "0.75rem", color: "var(--pencil-light)", marginTop: 2 }}>
                Reads up to 40 .py files (380 KB max) locally in your browser.
              </span>
            </div>
            <span className="btn-secondary">Browse folder</span>
            <input
              aria-label="Drop a Python folder"
              type="file"
              multiple
              webkitdirectory=""
              onChange={(e) => void handleFolderUpload(e)}
              hidden
            />
          </label>
        )}

        {step1Source === "swebench" && (
          <div>
            <label
              htmlFor="swebench-select"
              className="field-label"
              style={{ textTransform: "none", letterSpacing: 0 }}
            >
              Recorded SWE-bench data (not a live run)
            </label>
            <select
              id="swebench-select"
              aria-label="Recorded SWE-bench data (not a live run)"
              value={selectedSweId}
              onChange={(e) => handleLoadSweIssue(e.target.value)}
            >
              <option value="">
                {trajectories.length > 0
                  ? "Choose a recorded SWE-bench case..."
                  : "No recorded SWE-bench cases loaded"}
              </option>
              {trajectories.map((t) => (
                <option key={t.instance_id} value={t.instance_id}>
                  {t.instance_id} ({t.repo})
                </option>
              ))}
            </select>
          </div>
        )}

        {ingestStatus && (
          <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)", marginTop: 8 }}>
            {ingestStatus}
          </div>
        )}
      </section>

      {/* Blast-Radius X-Ray (appears ONLY after code is loaded and symbols exist) */}
      {hasCode && riskySymbols.length > 0 && (
        <section className="xray-strip" data-testid="blast-radius-xray" style={{ marginBottom: 0 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span
              className="field-label"
              style={{ margin: 0, textTransform: "none", letterSpacing: 0, fontSize: "0.86rem", color: "var(--ink-white)", fontWeight: 600 }}
            >
              Functions most likely to affect other files if changed
            </span>
          </div>
          <div className="xray-list">
            {riskySymbols.slice(0, 5).map((sym) => (
              <div key={`${sym.file}:${sym.symbol}`} className="xray-row">
                <div style={{ minWidth: 0 }}>
                  <div
                    className="mono"
                    style={{
                      fontSize: "0.82rem",
                      color: "var(--ink-white)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {sym.symbol}()
                  </div>
                  <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)" }}>
                    {sym.file} · {sym.caller_count} {sym.caller_count === 1 ? "caller" : "callers"}
                  </div>
                </div>
                <button
                  type="button"
                  className="file-tab"
                  style={{ flexShrink: 0 }}
                  onClick={() => handleTestRiskySymbol(sym)}
                >
                  Test Edit
                </button>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Step 2 — Add the change (appears ONLY after code is loaded) */}
      {hasCode && (
        <section className="panel" aria-label="Step 2: Add the change">
          <div className="field-group">
            <label htmlFor="loaded-file-select" className="field-label">
              2. Add the change
            </label>
            <select
              id="loaded-file-select"
              aria-label="Inspect a loaded Python file"
              value={activeFile}
              onChange={(e) => setActiveFile(e.target.value)}
            >
              <option value="">
                Inspect a loaded .py file (optional · {fileKeys.length} loaded)
              </option>
              {fileKeys.map((fname) => (
                <option key={fname} value={fname}>
                  {fname}
                </option>
              ))}
            </select>
            {activeFile && files[activeFile] !== undefined && (
              <textarea
                aria-label="Project Python file editor"
                className="code-editor"
                style={{ marginTop: 8 }}
                rows={5}
                value={files[activeFile]}
                onChange={(e) => {
                  setFiles({ ...files, [activeFile]: e.target.value });
                  markDirty();
                }}
              />
            )}
          </div>

          {mode === "compare" ? (
            <div className="field-group">
              <label htmlFor="diff-editor" className="field-label">
                Proposed change (unified diff)
              </label>
              {patches.length > 1 && (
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
                      <button
                        type="button"
                        aria-label={`Remove ${p.label}`}
                        className="file-tab"
                        style={{ padding: "2px 6px" }}
                        onClick={() => handleRemovePatchTab(idx)}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}
              <textarea
                id="diff-editor"
                className="code-editor"
                rows={6}
                placeholder="Paste a unified diff (--- / +++ / @@ lines)..."
                value={activePatch?.proposed_diff ?? ""}
                onChange={(e) => updateActivePatchDiff(e.target.value)}
              />
            </div>
          ) : (
            <div
              className="mono"
              style={{ fontSize: "0.76rem", color: "var(--pencil-light)", marginBottom: 14 }}
            >
              Live LLM (BYOK) mode active — Foresight will generate and prune 3 competing diffs from your loaded files.
            </div>
          )}

          <div className="field-group" style={{ marginBottom: 0 }}>
            <label
              htmlFor="issue-input"
              className="field-label"
              style={{ textTransform: "none", letterSpacing: 0 }}
            >
              What is the agent trying to fix?
            </label>
            <input
              id="issue-input"
              type="text"
              className="text-input"
              placeholder="Optional: describe the bug or goal"
              value={issue}
              onChange={(e) => {
                setIssue(e.target.value);
                markDirty();
              }}
            />
          </div>
        </section>
      )}

      {/* Step 3 — Run + Collapsed Advanced */}
      <section className="panel" aria-label="Step 3: Run">
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn-primary"
            disabled={runDisabled}
            onClick={() =>
              void (mode === "compare" ? handleRunForesight() : handleGenerateLiveBranches())
            }
          >
            {dirty && !loading && !runDisabled && <span className="fremen-dot" />}
            <span>
              {loading
                ? mode === "byok"
                  ? "Generating…"
                  : "Running…"
                : mode === "byok"
                  ? "Generate & Prune 3 Branches"
                  : "Run Foresight"}
            </span>
          </button>
          {runDisabledReason && (
            <span style={{ fontSize: "0.82rem", color: "var(--pencil-light)" }}>
              {runDisabledReason}
            </span>
          )}
        </div>

        {error && (
          <div className="error-banner" role="alert" data-testid="run-error" style={{ marginTop: 10, marginBottom: 0 }}>
            {error}
          </div>
        )}

        <details className="details-panel" data-testid="advanced-panel" style={{ marginTop: 12, marginBottom: 0 }}>
          <summary className="details-summary">Advanced</summary>
          <div style={{ padding: "0 14px 14px", display: "flex", flexDirection: "column", gap: 14 }}>
            <div>
              <span className="field-label">Evaluation Mode</span>
              <div style={{ display: "inline-flex", gap: 6, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className={`file-tab ${mode === "compare" ? "active" : ""}`}
                  onClick={() => {
                    setMode("compare");
                    setError(null);
                  }}
                >
                  Compare Diffs
                </button>
                <button
                  type="button"
                  className={`file-tab ${mode === "byok" ? "active" : ""}`}
                  onClick={() => {
                    setMode("byok");
                    setError(null);
                  }}
                >
                  Live LLM (BYOK)
                </button>
              </div>
            </div>

            {mode === "compare" ? (
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 6 }}>
                  <span className="field-label" style={{ margin: 0 }}>
                    Compare extra patches ({patches.length}/3)
                  </span>
                  {patches.length < 3 && (
                    <button type="button" className="file-tab" onClick={handleAddPatchTab}>
                      + Patch {patches.length === 1 ? "B" : "C"}
                    </button>
                  )}
                </div>
                <div className="file-tabs" style={{ marginBottom: 0 }}>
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
              </div>
            ) : (
              <div>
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
                <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-mid)", marginTop: 6 }}>
                  Key stays in memory for this request only; never stored.
                </div>
              </div>
            )}

            <div>
              <span className="field-label">Gating Sensitivity</span>
              <div className="segment-toggle" role="group" aria-label="Gating sensitivity mode">
                {(["strict", "calibrated", "permissive"] as GatingPreset[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    className={`segment-btn ${gatingPreset === key ? "active" : ""}`}
                    onClick={() => applyGatingPreset(key)}
                  >
                    {gatingPreset === key && <span className="fremen-dot" />}
                    <span>{GATING_PRESETS[key].label}</span>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)", marginBottom: 8 }}>
                Thresholds: δ={deltaVeto.toFixed(4)}, σ={sigmaFork.toFixed(4)}, {(tokenBudget / 1000).toFixed(0)}k
              </div>
              <div className="slider-grid" style={{ marginBottom: 0 }}>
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
                      hasManualThresholdEditRef.current = true;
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
                      hasManualThresholdEditRef.current = true;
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
            </div>
          </div>
        </details>
      </section>

      {/* Result View (NONE of these exist in the DOM before a run!) */}
      {result && (
        <>
          <VerdictBox result={result} />

          <DetailsPanel
            node={resolvePrimaryNode(result)}
            deltaVeto={deltaVeto}
            sigmaFork={sigmaFork}
            tokenBudget={tokenBudget}
          />

          <section className="tree-canvas-panel" style={{ marginBottom: 0 }}>
            {deltaMessage && (
              <div className="delta-bar" data-testid="run-delta-bar" style={{ marginBottom: 12 }}>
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

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 6 }}>
              <span className="field-label" style={{ margin: 0 }}>
                Branch Canvas ({result.eval_stage ?? "Pre-Commit M_pre"})
              </span>
              <span className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-mid)" }}>
                Click any branch node to inspect diff, PRM scores &amp; AST callers
              </span>
            </div>

            {treeLayout && (
              <div style={{ overflowX: "auto" }}>
                <svg
                  role="img"
                  aria-label="Live Multi-Branch Foresight Tree"
                  viewBox={`0 0 ${treeLayout.width} ${treeLayout.height}`}
                  style={{
                    width: "100%",
                    minWidth: 640,
                    height: treeLayout.height,
                    display: "block",
                    background: "#232428",
                    border: "1px solid var(--pencil-faint)",
                    borderRadius: 2,
                  }}
                >
                  {result.tree_edges.map((e, idx) => {
                    const src = treeLayout.pos.get(e.source);
                    const dst = treeLayout.pos.get(e.target);
                    if (!src || !dst) return null;
                    const isBt = e.kind === "backtrack";
                    const isCut = e.kind === "cutoff_trap";
                    const isRecEdge = dst.node.node_id === result.summary.recommended_node_id;
                    const midX = (src.x + dst.x) / 2;
                    const d = isBt
                      ? `M ${src.x} ${src.y + 12} Q ${midX} ${src.y + 42}, ${dst.x} ${dst.y + 12}`
                      : `M ${src.x} ${src.y} C ${midX} ${src.y}, ${midX} ${dst.y}, ${dst.x} ${dst.y}`;
                    return (
                      <path
                        key={`e-${idx}`}
                        className={`tree-edge-path ${isCut ? "tree-branch-veto" : ""}`}
                        d={d}
                        fill="none"
                        stroke={
                          isCut || isBt
                            ? "#ef4444"
                            : isRecEdge
                              ? "#ffffff"
                              : e.kind === "blind_spot"
                                ? "#80848e"
                                : "#b5bac1"
                        }
                        strokeWidth={isRecEdge ? 2.2 : isBt ? 1.3 : 1.6}
                        strokeDasharray={isCut || isBt ? "4 3" : e.kind === "blind_spot" ? "2 3" : undefined}
                      />
                    );
                  })}

                  {Array.from(treeLayout.pos.values()).map(({ x, y, node }) => {
                    const isSel = node.node_id === selectedNodeId;
                    const isCut = node.branch_type === "cutoff_trap";
                    const isRec = node.node_id === result.summary.recommended_node_id;
                    const stroke = isSel
                      ? "#1d6fff"
                      : isCut
                        ? "#ef4444"
                        : isRec || node.branch_type === "passing_path"
                          ? "#ffffff"
                          : "#80848e";
                    return (
                      <g
                        key={node.node_id}
                        className={`tree-branch-group tree-node-interactive ${isCut ? "tree-branch-veto" : ""}`}
                        transform={`translate(${x}, ${y})`}
                        tabIndex={0}
                        role="button"
                        aria-label={`${node.branch_label}: ${node.gate_action}, ${Math.round(node.p_pass * 100)}% pass`}
                        onClick={() => setSelectedNodeId(node.node_id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            setSelectedNodeId(node.node_id);
                          }
                        }}
                        style={{ cursor: "pointer" }}
                        data-testid={`branch-node-${node.node_id}`}
                      >
                        <circle
                          r={isSel ? 16 : 13}
                          fill="#2b2d31"
                          stroke={stroke}
                          strokeWidth={isSel ? 2.5 : isRec ? 2 : 1.5}
                          strokeDasharray={isCut ? "3 2" : undefined}
                        />
                        {(isSel || isRec) && <circle cx={0} cy={-21} r={3} fill="#1d6fff" />}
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
                            fontSize="10.5"
                            fontFamily="var(--font-mono)"
                          >
                            {node.branch_label.slice(0, 34)} · V={node.value_pre.toFixed(2)}
                            {isRec ? " · BEST" : ""}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              </div>
            )}
          </section>

          <section className="panel" aria-label="Selected Branch Inspector">
            {selectedNode && (
              <div className="verdict-banner" style={{ marginBottom: 14 }}>
                <div className="verdict-head" style={{ flexWrap: "wrap", gap: 8 }}>
                  <div>
                    <strong className="mono" style={{ color: "var(--ink-white)" }}>
                      {selectedNode.node_id} · {selectedNode.branch_label}
                    </strong>
                    <div style={{ fontSize: "0.8rem", color: "var(--pencil-bright)", marginTop: 2 }}>
                      {selectedNode.action_summary}
                    </div>
                  </div>
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    {selectedNode.unified_diff && (
                      <button
                        type="button"
                        className="btn-secondary"
                        style={{ padding: "4px 9px", fontSize: "0.75rem" }}
                        onClick={() => void copyText(`diff-${selectedNode.node_id}`, selectedNode.unified_diff || "")}
                      >
                        {copiedKey === `diff-${selectedNode.node_id}` ? "Copied ✓" : "Copy Winning .diff"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-secondary"
                      style={{ padding: "4px 9px", fontSize: "0.75rem" }}
                      onClick={() => handleCopyPRCheck(selectedNode)}
                    >
                      {copiedKey === `pr-${selectedNode.node_id}` ? "Copied ✓" : "Copy GitHub PR Check"}
                    </button>
                    <span className={`tag ${selectedNode.branch_type === "cutoff_trap" ? "veto" : "commit"}`}>
                      {selectedNode.gate_action}
                    </span>
                  </div>
                </div>

                <p style={{ margin: "8px 0 0", fontSize: "0.79rem", color: "var(--pencil-light)" }}>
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
                    <div className="metric-cell-label">AST Callers / Diff</div>
                    <div className="metric-cell-val">
                      {selectedNode.call_graph_fan_in} · +{selectedNode.source_diff_lines}src / +
                      {selectedNode.test_diff_lines}tst
                    </div>
                  </div>
                  <div className="metric-cell">
                    <div className="metric-cell-label" style={{ textTransform: "none" }}>
                      V_pre / σ (5-model)
                    </div>
                    <div className="metric-cell-val">
                      {selectedNode.value_pre.toFixed(3)} · ±{selectedNode.sigma.toFixed(3)}
                    </div>
                  </div>
                </div>

                {selectedNode.unified_diff && (
                  <pre className="backtrack-box" style={{ maxHeight: 165, overflow: "auto", marginTop: 10 }}>
                    {selectedNode.unified_diff}
                  </pre>
                )}
              </div>
            )}

            {/* Merged AST Call-Graph for the evaluated edit */}
            <div className="metric-cell" data-testid="ast-call-graph">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 6 }}>
                <span className="metric-cell-label" style={{ margin: 0, textTransform: "none", letterSpacing: 0, fontSize: "0.78rem", color: "var(--ink-body)" }}>
                  Other unmodified files calling symbols in the edited file(s) (
                  {selectedNode?.call_graph_fan_in ?? result.call_graph_fan_in ?? 0} caller files)
                </span>
                <span className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-mid)" }}>
                  Hover any file box to trace imports
                </span>
              </div>

              {astGraphData.edges.length === 0 ? (
                <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)" }}>
                  No other unmodified files call symbols in the edited file(s) for this branch.
                </div>
              ) : (
                <svg
                  role="img"
                  aria-label="Live Interactive AST Call Graph"
                  viewBox={`0 0 500 ${astGraphData.height}`}
                  style={{
                    width: "100%",
                    height: astGraphData.height,
                    display: "block",
                    background: "#232428",
                    border: "1px solid var(--pencil-faint)",
                    borderRadius: 2,
                  }}
                >
                  {astGraphData.edges.map((e, idx) => {
                    const cIdx = astGraphData.callers.indexOf(e.source);
                    const tIdx = astGraphData.targets.indexOf(e.target);
                    if (cIdx < 0 || tIdx < 0) return null;
                    const y1 = 24 + cIdx * 36;
                    const y2 = 24 + tIdx * 36;
                    const isRelated =
                      hoveredEdgeIdx === idx ||
                      hoveredFile === e.source ||
                      hoveredFile === e.target;
                    const hasHover = hoveredFile !== null || hoveredEdgeIdx !== null;
                    const isVeto = selectedNode?.gate_action === "VETO";
                    const strokeColor = isRelated
                      ? isVeto
                        ? "#ef4444"
                        : "#dbdee1"
                      : "#4e5058";
                    return (
                      <g
                        key={`ast-e-${idx}`}
                        className="ast-edge-line"
                        style={{ opacity: hasHover && !isRelated ? 0.25 : 1 }}
                        onMouseEnter={() => setHoveredEdgeIdx(idx)}
                        onMouseLeave={() => setHoveredEdgeIdx(null)}
                      >
                        <line
                          x1={178}
                          y1={y1}
                          x2={316}
                          y2={y2}
                          stroke={strokeColor}
                          strokeWidth={isRelated ? 1.8 : 1.1}
                          strokeDasharray={isVeto ? "4 3" : undefined}
                        />
                        {isRelated && (
                          <text
                            x={247}
                            y={(y1 + y2) / 2 - 4}
                            textAnchor="middle"
                            fill="#ffffff"
                            fontSize="9"
                            fontFamily="var(--font-mono)"
                          >
                            {e.symbol}()
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {astGraphData.callers.map((file, idx) => {
                    const y = 10 + idx * 36;
                    const isDirect =
                      hoveredFile === file ||
                      (hoveredFile !== null &&
                        astGraphData.edges.some((e) => e.source === file && e.target === hoveredFile)) ||
                      (hoveredEdgeIdx !== null && astGraphData.edges[hoveredEdgeIdx]?.source === file);
                    const hasHover = hoveredFile !== null || hoveredEdgeIdx !== null;
                    return (
                      <g
                        key={`c-${file}`}
                        className="ast-node-box"
                        style={{ opacity: hasHover && !isDirect ? 0.25 : 1, cursor: "pointer" }}
                        onMouseEnter={() => setHoveredFile(file)}
                        onMouseLeave={() => setHoveredFile(null)}
                      >
                        <rect
                          x={12}
                          y={y}
                          width={166}
                          height={26}
                          rx={2}
                          fill="#2b2d31"
                          stroke={isDirect ? "#dbdee1" : "#4e5058"}
                          strokeWidth={isDirect ? 1.5 : 1}
                        />
                        {isDirect && <circle cx={21} cy={y + 13} r={3} fill="#1d6fff" />}
                        <text
                          x={isDirect ? 29 : 20}
                          y={y + 16.5}
                          fill="#e3e5e8"
                          fontSize="9.5"
                          fontFamily="var(--font-mono)"
                        >
                          {file.slice(-22)}
                        </text>
                      </g>
                    );
                  })}

                  {astGraphData.targets.map((file, idx) => {
                    const y = 10 + idx * 36;
                    const isDirect =
                      hoveredFile === file ||
                      (hoveredFile !== null &&
                        astGraphData.edges.some((e) => e.target === file && e.source === hoveredFile)) ||
                      (hoveredEdgeIdx !== null && astGraphData.edges[hoveredEdgeIdx]?.target === file);
                    const hasHover = hoveredFile !== null || hoveredEdgeIdx !== null;
                    return (
                      <g
                        key={`t-${file}`}
                        className="ast-node-box"
                        style={{ opacity: hasHover && !isDirect ? 0.25 : 1, cursor: "pointer" }}
                        onMouseEnter={() => setHoveredFile(file)}
                        onMouseLeave={() => setHoveredFile(null)}
                      >
                        <rect
                          x={316}
                          y={y}
                          width={172}
                          height={26}
                          rx={2}
                          fill="#313338"
                          stroke={isDirect ? "#ffffff" : "#80848e"}
                          strokeWidth={isDirect ? 1.6 : 1.1}
                        />
                        {isDirect && <circle cx={325} cy={y + 13} r={3} fill="#1d6fff" />}
                        <text
                          x={isDirect ? 333 : 324}
                          y={y + 16.5}
                          fill="#ffffff"
                          fontSize="9.5"
                          fontFamily="var(--font-mono)"
                        >
                          {file.slice(-22)}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>
          </section>
        </>
      )}
    </div>
  );
};

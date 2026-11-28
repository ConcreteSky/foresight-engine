import { useEffect, useState } from "react";
import {
  fetchBenchmarks,
  fetchReplays,
  fetchTrajectories,
  type BenchmarksResponse,
  type ReplayEntry,
  type TrajectoryTree,
  type TreeNode,
} from "./api/client";
import { BenchmarkPanel } from "./components/BenchmarkPanel";
import { ForesightHorizon } from "./components/ForesightHorizon";
import { LiveSandbox } from "./components/LiveSandbox";
import { NodeInspector } from "./components/NodeInspector";
import { ReplayComparison } from "./components/ReplayComparison";

type ActiveTab = "sandbox" | "explorer" | "benchmarks";

export default function App() {
  const [tab, setTab] = useState<ActiveTab>("sandbox");
  const [showHero, setShowHero] = useState(true);
  const [trajectories, setTrajectories] = useState<TrajectoryTree[]>([]);
  const [replays, setReplays] = useState<ReplayEntry[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [selectedIssueIdx, setSelectedIssueIdx] = useState(0);
  const [stepLimit, setStepLimit] = useState(10);
  const [selectedNode, setSelectedNode] = useState<TreeNode | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    Promise.all([fetchTrajectories(), fetchReplays(), fetchBenchmarks()])
      .then(([trajRes, repRes, benchRes]) => {
        if (!active) return;
        setTrajectories(trajRes.trajectories ?? []);
        setReplays(repRes.replays ?? []);
        setBenchmarks(benchRes);
        if (trajRes.trajectories?.length) {
          const first = trajRes.trajectories[0];
          setStepLimit(Math.max(1, first.max_steps - 1));
          setSelectedNode(first.nodes[0] ?? null);
        }
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load Foresight artifacts");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const currentTree = trajectories[selectedIssueIdx] ?? null;

  const handleIssueChange = (idx: number) => {
    setSelectedIssueIdx(idx);
    const next = trajectories[idx];
    if (next) {
      setStepLimit(Math.max(1, next.max_steps - 1));
      setSelectedNode(next.nodes[0] ?? null);
    }
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div>
          <h1 className="brand-title">Execution-Grounded Foresight Engine</h1>
          <p className="brand-sub">
            Live Python AST Call-Graph Blast Radius · Trained 5-Model PRM · Additive Budget-Aware Backtracking
          </p>
        </div>

        <nav className="tab-nav" aria-label="Primary views">
          <button
            className={`tab-btn ${tab === "sandbox" ? "active" : ""}`}
            onClick={() => setTab("sandbox")}
          >
            1. Live Foresight Sandbox
          </button>
          <button
            className={`tab-btn ${tab === "explorer" ? "active" : ""}`}
            onClick={() => setTab("explorer")}
          >
            2. SWE-Agent Explorer
          </button>
          <button
            className={`tab-btn ${tab === "benchmarks" ? "active" : ""}`}
            onClick={() => setTab("benchmarks")}
          >
            3. Science &amp; Benchmarks
          </button>
        </nav>
      </header>

      {showHero && (
        <section className="hero-banner">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12 }}>
            <div>
              <p style={{ margin: 0, fontSize: "0.9rem" }}>
                Evaluates proposed coding-agent edits <strong>before execution</strong> using live Python AST
                call-graph blast radius and a calibrated 5-model Process Reward Model—vetoing risky edits,
                backtracking when viability collapses, and forking only on uncertainty blind spots.
              </p>
              <div className="hero-steps mono">
                <span>1. Pick or paste Python code &amp; diff</span>
                <span>→</span>
                <span>2. Adjust δ_veto / σ_fork thresholds</span>
                <span>→</span>
                <span>3. Watch Foresight VETO / FORK / COMMIT live</span>
              </div>
            </div>
            <button
              type="button"
              className="tab-btn"
              style={{ padding: "4px 10px", fontSize: "0.75rem" }}
              onClick={() => setShowHero(false)}
            >
              Hide
            </button>
          </div>
        </section>
      )}

      {tab === "sandbox" && <LiveSandbox />}

      {tab === "explorer" && (
        <div>
          {loading && <div className="card">Loading real multi-rollout SWE-agent trajectories…</div>}
          {error && (
            <div className="card" style={{ borderColor: "var(--red)" }}>
              {error}
            </div>
          )}
          {!loading && !error && currentTree && (
            <>
              <div className="controls-row">
                <label htmlFor="issue-select" style={{ fontSize: "0.875rem", color: "var(--muted)" }}>
                  Held-out Bug:
                </label>
                <select
                  id="issue-select"
                  value={selectedIssueIdx}
                  onChange={(e) => handleIssueChange(Number(e.target.value))}
                >
                  {trajectories.map((t, i) => (
                    <option key={t.instance_id} value={i}>
                      {t.instance_id} ({t.repo})
                    </option>
                  ))}
                </select>

                <label htmlFor="step-scrubber" style={{ fontSize: "0.875rem", color: "var(--muted)" }}>
                  Timeline Scrubber: <strong className="mono">Step 1 → {stepLimit + 1}</strong>
                </label>
                <input
                  id="step-scrubber"
                  type="range"
                  min={0}
                  max={Math.max(0, currentTree.max_steps - 1)}
                  value={stepLimit}
                  onChange={(e) => setStepLimit(Number(e.target.value))}
                />
              </div>

              <div className="horizon-grid">
                <ForesightHorizon
                  tree={currentTree}
                  maxVisibleStep={stepLimit}
                  selectedNodeId={selectedNode?.node_id ?? null}
                  onSelectNode={setSelectedNode}
                />
                <NodeInspector node={selectedNode} />
              </div>

              <div style={{ marginTop: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: "1rem" }}>
                  Side-by-Side Unsteered vs. Foresight-Steered Replay
                </h3>
                <ReplayComparison replays={replays} />
              </div>
            </>
          )}
        </div>
      )}

      {tab === "benchmarks" && (
        <div>
          <BenchmarkPanel benchmarks={benchmarks} />
          <div className="card" style={{ marginTop: 16, fontSize: "0.85rem", color: "var(--muted)" }}>
            <strong>Full Reproducibility &amp; Workshop Paper:</strong>{" "}
            <a
              href="https://github.com/ConcreteSky/foresight-engine/blob/main/docs/TECHNICAL_REPORT.md"
              target="_blank"
              rel="noreferrer"
              style={{ color: "var(--gold)" }}
            >
              docs/TECHNICAL_REPORT.md
            </a>{" "}
            ·{" "}
            <a
              href="https://github.com/ConcreteSky/foresight-engine/blob/main/docs/ERROR_ANALYSIS.md"
              target="_blank"
              rel="noreferrer"
              style={{ color: "var(--gold)" }}
            >
              docs/ERROR_ANALYSIS.md
            </a>{" "}
            ·{" "}
            <a
              href="https://github.com/ConcreteSky/foresight-engine"
              target="_blank"
              rel="noreferrer"
              style={{ color: "var(--gold)" }}
            >
              GitHub Repository
            </a>
          </div>
        </div>
      )}
    </div>
  );
}

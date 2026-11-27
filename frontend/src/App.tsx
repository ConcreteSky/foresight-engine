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
import { NodeInspector } from "./components/NodeInspector";
import { ReplayComparison } from "./components/ReplayComparison";

type ActiveTab = "horizon" | "replay" | "benchmarks";

export default function App() {
  const [tab, setTab] = useState<ActiveTab>("horizon");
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
          <h1 className="brand-title">Execution-Grounded Foresight Horizon</h1>
          <p className="brand-sub">
            Multi-Horizon Implicit World Model · Additive Budget-Aware Backtracking · Uncertainty-Gated Worktrees
          </p>
        </div>

        <nav className="tab-nav" aria-label="Primary views">
          <button
            className={`tab-btn ${tab === "horizon" ? "active" : ""}`}
            onClick={() => setTab("horizon")}
          >
            1. Foresight Horizon
          </button>
          <button
            className={`tab-btn ${tab === "replay" ? "active" : ""}`}
            onClick={() => setTab("replay")}
          >
            2. Unsteered vs. Foresight
          </button>
          <button
            className={`tab-btn ${tab === "benchmarks" ? "active" : ""}`}
            onClick={() => setTab("benchmarks")}
          >
            3. Science &amp; Benchmarks
          </button>
        </nav>
      </header>

      {loading && <div className="card">Loading real multi-rollout artifacts…</div>}
      {error && (
        <div className="card" style={{ borderColor: "var(--red)" }}>
          {error}
        </div>
      )}

      {!loading && !error && tab === "horizon" && (
        <div>
          {currentTree ? (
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
            </>
          ) : (
            <div className="card">
              No exported trajectories found. Run <code>scripts/export_web_artifacts.py</code>.
            </div>
          )}
        </div>
      )}

      {!loading && !error && tab === "replay" && <ReplayComparison replays={replays} />}
      {!loading && !error && tab === "benchmarks" && <BenchmarkPanel benchmarks={benchmarks} />}
    </div>
  );
}

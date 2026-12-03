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
import { OnboardingIntro } from "./components/OnboardingIntro";
import { ReplayComparison } from "./components/ReplayComparison";
import { SandwormBackdrop, SandwormMawMark } from "./components/ShaiHuludArt";

type ActiveTab = "live" | "replays" | "benchmarks";

const INTRO_KEY = "foresight_intro_seen";
const HINT_KEY = "foresight_start_hint_dismissed";

export default function App() {
  const [showIntro, setShowIntro] = useState<boolean>(() => {
    try {
      return !window.sessionStorage.getItem(INTRO_KEY);
    } catch {
      return false;
    }
  });
  const [showStartHint, setShowStartHint] = useState<boolean>(() => {
    try {
      return !window.sessionStorage.getItem(HINT_KEY);
    } catch {
      return true;
    }
  });
  const [tab, setTab] = useState<ActiveTab>("live");
  const [trajectories, setTrajectories] = useState<TrajectoryTree[]>([]);
  const [replays, setReplays] = useState<ReplayEntry[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [selectedIssueIdx, setSelectedIssueIdx] = useState(0);
  const [stepLimit, setStepLimit] = useState(10);
  const [selectedNode, setSelectedNode] = useState<TreeNode | null>(null);
  const [loading, setLoading] = useState(true);
  const [benchmarksLoading, setBenchmarksLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchBenchmarks()
      .then((benchRes) => {
        if (!active) return;
        setBenchmarks(benchRes);
        setBenchmarksLoading(false);
      })
      .catch(() => {
        if (!active) return;
        setBenchmarksLoading(false);
      });

    Promise.all([fetchTrajectories(), fetchReplays()])
      .then(([trajRes, repRes]) => {
        if (!active) return;
        setTrajectories(trajRes.trajectories ?? []);
        setReplays(repRes.replays ?? []);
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

  const dismissIntro = () => {
    try {
      window.sessionStorage.setItem(INTRO_KEY, "1");
    } catch {
      // ignore storage errors
    }
    setShowIntro(false);
  };

  const dismissStartHint = () => {
    try {
      window.sessionStorage.setItem(HINT_KEY, "1");
    } catch {
      // ignore storage errors
    }
    setShowStartHint(false);
  };

  if (showIntro) {
    return (
      <OnboardingIntro
        onContinue={dismissIntro}
        datasetStats={benchmarks?.dataset_stats ?? null}
      />
    );
  }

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
    <div className="app-wrapper">
      <SandwormBackdrop variant="workspace" />

      <header className="app-header">
        <div className="app-header-inner">
          <div className="header-brand">
            <SandwormMawMark size={24} />
            <span>Foresight Engine</span>
          </div>

          <nav className="header-nav" aria-label="Primary navigation">
            <button
              type="button"
              className={`nav-item ${tab === "live" ? "active" : ""}`}
              onClick={() => setTab("live")}
            >
              {tab === "live" && <span className="fremen-dot" />}
              <span>Try It Live</span>
            </button>
            <button
              type="button"
              className={`nav-item ${tab === "replays" ? "active" : ""}`}
              onClick={() => setTab("replays")}
            >
              {tab === "replays" && <span className="fremen-dot" />}
              <span>Agent Replays</span>
            </button>
            <button
              type="button"
              className={`nav-item ${tab === "benchmarks" ? "active" : ""}`}
              onClick={() => setTab("benchmarks")}
            >
              {tab === "benchmarks" && <span className="fremen-dot" />}
              <span>Benchmarks</span>
            </button>
          </nav>

          <div className="header-actions">
            <button type="button" className="text-link-btn" onClick={() => setShowIntro(true)}>
              Intro
            </button>
            <a
              href="https://github.com/ConcreteSky/foresight-engine"
              target="_blank"
              rel="noreferrer"
            >
              GitHub ↗
            </a>
          </div>
        </div>
      </header>

      {showStartHint && tab === "live" && (
        <div className="first-run-bar" role="status" data-testid="first-run-bar">
          <div className="first-run-bar-inner">
            <span>
              <span className="fremen-dot" style={{ marginRight: 8 }} />
              Start here: Drop a local Python folder, paste any public GitHub PR URL, or pick a real
              SWE-bench PR — then hit <strong>Run Foresight</strong>.
            </span>
            <button
              type="button"
              className="first-run-dismiss"
              aria-label="Dismiss quick start tip"
              onClick={dismissStartHint}
            >
              ×
            </button>
          </div>
        </div>
      )}

      <main className="app-main">
        <div style={{ display: tab === "live" ? undefined : "none" }}>
          <LiveSandbox
            trajectories={trajectories}
            calibratedThresholds={
              benchmarks?.loro_calibration
                ? {
                    delta_veto: benchmarks.loro_calibration.delta_veto,
                    sigma_fork: benchmarks.loro_calibration.sigma_fork,
                  }
                : null
            }
          />
        </div>

        {tab === "replays" && (
          <div>
            {loading && <div className="panel">Loading held-out SWE-agent trajectories…</div>}
            {error && <div className="panel">{error}</div>}
            {!loading && !error && currentTree && (
              <>
                <div className="controls-bar">
                  <div style={{ display: "flex", alignItems: "center", gap: 12, flex: "1 1 240px", minWidth: 0 }}>
                    <label htmlFor="issue-select" className="field-label" style={{ margin: 0, whiteSpace: "nowrap" }}>
                      Held-Out Bug
                    </label>
                    <select
                      id="issue-select"
                      value={selectedIssueIdx}
                      onChange={(e) => handleIssueChange(Number(e.target.value))}
                      style={{ width: "100%", maxWidth: 360, minWidth: 0 }}
                    >
                      {trajectories.map((t, i) => (
                        <option key={t.instance_id} value={i}>
                          {t.instance_id} ({t.repo})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: 12, flex: "1 1 220px", minWidth: 0 }}>
                    <label htmlFor="step-scrubber" className="field-label" style={{ margin: 0, whiteSpace: "nowrap" }}>
                      Step 1 → {stepLimit + 1}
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
                </div>

                <div className="horizon-layout">
                  <ForesightHorizon
                    tree={currentTree}
                    maxVisibleStep={stepLimit}
                    selectedNodeId={selectedNode?.node_id ?? null}
                    onSelectNode={setSelectedNode}
                  />
                  <NodeInspector node={selectedNode} />
                </div>

                <ReplayComparison replays={replays} />
              </>
            )}
          </div>
        )}

        {tab === "benchmarks" && (
          <BenchmarkPanel benchmarks={benchmarks} loading={benchmarksLoading} />
        )}
      </main>
    </div>
  );
}

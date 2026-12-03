import { useEffect, useState } from "react";
import {
  fetchBenchmarks,
  fetchReplays,
  fetchTrajectories,
  type BenchmarksResponse,
  type ReplayEntry,
  type TrajectoryTree,
} from "./api/client";
import { BenchmarkPanel } from "./components/BenchmarkPanel";
import { LiveSandbox } from "./components/LiveSandbox";
import { OnboardingIntro } from "./components/OnboardingIntro";
import { ReplayComparison } from "./components/ReplayComparison";
import { SandwormBackdrop, SandwormMawMark } from "./components/ShaiHuludArt";

type ActiveTab = "live" | "replays" | "benchmarks";

const INTRO_KEY = "foresight_intro_seen";

export default function App() {
  const [showIntro, setShowIntro] = useState<boolean>(() => {
    try {
      return !window.sessionStorage.getItem(INTRO_KEY);
    } catch {
      return false;
    }
  });
  const [tab, setTab] = useState<ActiveTab>("live");
  const [trajectories, setTrajectories] = useState<TrajectoryTree[]>([]);
  const [replays, setReplays] = useState<ReplayEntry[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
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

  if (showIntro) {
    return (
      <OnboardingIntro
        onContinue={dismissIntro}
        datasetStats={benchmarks?.dataset_stats ?? null}
      />
    );
  }

  return (
    <div className="app-shell">
      <SandwormBackdrop variant="workspace" />
      <header className="app-header">
        <div className="app-header-inner">
          <div className="header-brand">
            <SandwormMawMark size={22} />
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
          <ReplayComparison
            replays={replays}
            trajectories={trajectories}
            loading={loading}
            error={error}
          />
        )}

        {tab === "benchmarks" && (
          <BenchmarkPanel benchmarks={benchmarks} loading={benchmarksLoading} />
        )}
      </main>
    </div>
  );
}

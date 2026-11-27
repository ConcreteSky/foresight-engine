import React from "react";
import type { BenchmarksResponse } from "../api/client";

interface BenchmarkPanelProps {
  benchmarks: BenchmarksResponse | null;
}

const POLICY_LABELS: Record<string, string> = {
  strong_heuristic: "Strong Heuristic Baseline",
  matched_token_best_of_n: "Matched-Token Best-of-N",
  depth1_prm: "Depth-1 PRM (Pre-Commit Only)",
  foresight_tree_search: "Foresight Tree Search (Full)",
};

export const BenchmarkPanel: React.FC<BenchmarkPanelProps> = ({ benchmarks }) => {
  if (!benchmarks || !benchmarks.loro_calibration) {
    return (
      <div className="card">
        <p style={{ color: "var(--muted)" }}>
          No exported benchmark metrics found. Run training and{" "}
          <code>scripts/export_web_artifacts.py</code>.
        </p>
      </div>
    );
  }

  const cal = benchmarks.loro_calibration;
  const stats = benchmarks.dataset_stats;
  const fourWay = benchmarks.four_way_benchmark ?? {};
  const curve = cal.risk_coverage_curve ?? [];

  const svgPoints = curve
    .map((pt) => {
      const x = 36 + pt.coverage * 280;
      const y = 140 - pt.selective_risk * 110;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div>
      {benchmarks.data_tier !== "production" && (
        <div
          className="card"
          style={{
            marginBottom: 16,
            borderColor: "var(--gold)",
            fontSize: "0.85rem",
          }}
        >
          <strong>Data Tier:</strong> <span className="mono">{benchmarks.data_tier}</span> (
          {benchmarks.compute_env ?? "local_cpu"}). Full Colab Pro (<code>cloud_gpu</code>) + Exp
          0B production metrics replace this banner in Phase B.
        </div>
      )}

      <div className="bench-grid">
        <section className="card">
          <h3 style={{ marginTop: 0 }}>LORO Cross-Repo Calibration</h3>
          <div className="metric-grid">
            <div className="metric-box">
              <div className="metric-label">Overall Cross-Repo AUROC</div>
              <div className="metric-val mono" style={{ color: "var(--gold)" }}>
                {cal.overall_auroc.toFixed(4)}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Veto Precision</div>
              <div className="metric-val mono" style={{ color: "var(--emerald)" }}>
                {(cal.veto_precision * 100).toFixed(1)}%
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Tuned δ_veto / σ_fork</div>
              <div className="metric-val mono">
                {cal.delta_veto.toFixed(3)} / {cal.sigma_fork.toFixed(3)}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Worktree Fork Rate</div>
              <div className="metric-val mono">{(cal.fork_rate * 100).toFixed(1)}%</div>
            </div>
          </div>

          <h4 style={{ marginBottom: 8, marginTop: 16 }}>Selective Risk-Coverage Curve</h4>
          <svg
            width={340}
            height={165}
            style={{ background: "#0b0e14", borderRadius: 6, border: "1px solid var(--border)" }}
          >
            <line x1={36} y1={140} x2={316} y2={140} stroke="#30363d" />
            <line x1={36} y1={24} x2={36} y2={140} stroke="#30363d" />
            {svgPoints && (
              <polyline fill="none" stroke="#f59e0b" strokeWidth={2.5} points={svgPoints} />
            )}
            <text x={176} y={158} textAnchor="middle" fill="#8b949e" fontSize="10" fontFamily="var(--mono)">
              Coverage (0.1 → 1.0)
            </text>
            <text
              x={14}
              y={86}
              textAnchor="middle"
              fill="#8b949e"
              fontSize="10"
              fontFamily="var(--mono)"
              transform="rotate(-90 14 86)"
            >
              Risk
            </text>
          </svg>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>
            4-Way Matched-Token Benchmark{" "}
            <span className="mono" style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
              (budget {(benchmarks.token_budget ?? 40000).toLocaleString()} tok)
            </span>
          </h3>
          {Object.entries(fourWay).map(([key, s]) => (
            <div key={key} className="bar-row">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem" }}>
                <span>{POLICY_LABELS[key] ?? key}</span>
                <span className="mono">
                  {(s.clean_pass_rate * 100).toFixed(1)}% clean · {Math.round(s.mean_tokens_used)}{" "}
                  tok
                </span>
              </div>
              <div className="bar-track">
                <div
                  className={`bar-fill ${key === "foresight_tree_search" ? "foresight" : ""}`}
                  style={{ width: `${Math.max(4, Math.round(s.clean_pass_rate * 100))}%` }}
                />
              </div>
            </div>
          ))}

          {stats && (
            <div style={{ marginTop: 18, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
              <h4 style={{ margin: "0 0 8px" }}>Dataset Provenance & Coverage</h4>
              <div className="mono" style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
                Source: {benchmarks.source_dataset}
                <br />
                Issues: {stats.num_issues} · Rollouts: {stats.num_trajectories} · Steps:{" "}
                {stats.num_step_records} · Repos: {stats.num_repos}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

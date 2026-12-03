import React from "react";
import type { BenchmarksResponse } from "../api/client";

interface BenchmarkPanelProps {
  benchmarks: BenchmarksResponse | null;
  loading?: boolean;
}

const POLICY_LABELS: Record<string, string> = {
  strong_heuristic: "Strong Heuristic Baseline",
  matched_token_best_of_n: "Best-of-N (40k cap)",
  depth1_prm: "Depth-1 PRM (Pre-Commit Only)",
  foresight_tree_search: "Foresight Tree Search (Full)",
};

const DELTA_POLICY_LABELS: Record<string, string> = {
  foresight_tree_search: "Foresight",
  strong_heuristic: "Strong Heuristic",
  matched_token_best_of_n: "Best-of-N (40k cap)",
  best_of_n_40k: "Best-of-N (40k cap)",
  depth1_prm: "Depth-1 PRM",
};

function formatPairedDeltaLabel(pair: string): string {
  return pair
    .split(" - ")
    .map((part) => DELTA_POLICY_LABELS[part.trim()] ?? part.trim())
    .join(" − ");
}

export const BenchmarkPanel: React.FC<BenchmarkPanelProps> = ({ benchmarks, loading = false }) => {
  if (loading) {
    return (
      <div className="panel">
        <p style={{ color: "var(--pencil-mid)", margin: 0 }}>
          Loading benchmark metrics…
        </p>
      </div>
    );
  }

  if (!benchmarks || !benchmarks.loro_calibration) {
    return (
      <div className="panel">
        <p style={{ color: "var(--pencil-mid)", margin: 0 }}>
          No exported benchmark metrics found.
        </p>
      </div>
    );
  }

  const cal = benchmarks.loro_calibration;
  const stats = benchmarks.dataset_stats;
  const fourWay = benchmarks.four_way_benchmark ?? {};
  const foresightSummary = fourWay.foresight_tree_search;
  const bestOfNSummary = fourWay.matched_token_best_of_n;
  const curve = cal.risk_coverage_curve ?? [];

  const svgPoints = curve
    .map((pt) => {
      const x = 38 + pt.coverage * 280;
      const y = 152 - pt.selective_risk * 1100;
      return `${x.toFixed(1)},${Math.max(20, Math.min(152, y)).toFixed(1)}`;
    })
    .join(" ");

  return (
    <div>
      {/* Editorial 4-KPI Row */}
      <div className="kpi-row">
        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">Cross-Repo LORO AUROC</div>
          <div className="metric-cell-val" style={{ fontSize: "1.5rem", display: "flex", alignItems: "center", gap: 8 }}>
            <span className="fremen-dot" />
            <span>{cal.overall_auroc.toFixed(4)}</span>
          </div>
          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)", marginTop: 4 }}>
            {stats ? `${stats.num_repos} unseen repos · ${stats.num_issues} issues` : "Repo-disjoint LORO"}
          </div>
        </div>

        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">Veto Precision</div>
          <div className="metric-cell-val" style={{ fontSize: "1.5rem" }}>
            {(cal.veto_precision * 100).toFixed(2)}%
          </div>
          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)", marginTop: 4 }}>
            Fork rate {(cal.fork_rate * 100).toFixed(2)}% (≤ 15% cap)
          </div>
        </div>

        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">False-Veto Rate on Wins</div>
          <div className="metric-cell-val" style={{ fontSize: "1.5rem" }}>
            {((cal.false_veto_rate_on_pass ?? 0) * 100).toFixed(2)}%
          </div>
          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)", marginTop: 4 }}>
            δ_veto {cal.delta_veto.toFixed(4)} · σ_fork {cal.sigma_fork.toFixed(4)}
          </div>
        </div>

        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">Foresight Regression Rate</div>
          <div className="metric-cell-val" style={{ fontSize: "1.5rem" }}>
            {foresightSummary ? `${(foresightSummary.regression_rate * 100).toFixed(2)}%` : "—"}
          </div>
          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--pencil-mid)", marginTop: 4 }}>
            {bestOfNSummary
              ? `vs. ${(bestOfNSummary.regression_rate * 100).toFixed(2)}% Best-of-N`
              : "Offline 40k-cap replay"}
          </div>
        </div>
      </div>

      <div className="bench-split">
        {/* Monochrome + Pinpoint Fremen Blue Selective Risk-Coverage Curve */}
        <section className="panel">
          <h3 className="panel-title">Selective Risk-Coverage Curve (LORO)</h3>
          <svg
            width="100%"
            viewBox="0 0 360 185"
            style={{ background: "#232428", border: "1px solid var(--pencil-faint)", borderRadius: 2 }}
          >
            <line x1={38} y1={152} x2={328} y2={152} stroke="#4e5058" />
            <line x1={38} y1={20} x2={38} y2={152} stroke="#4e5058" />
            <line x1={276} y1={20} x2={276} y2={152} stroke="#383a40" strokeDasharray="3 3" />
            {svgPoints && (
              <polyline fill="none" stroke="#d4d4d4" strokeWidth={1.8} points={svgPoints} />
            )}
            {curve.map((pt, i) => {
              const x = 38 + pt.coverage * 280;
              const y = Math.max(20, Math.min(152, 152 - pt.selective_risk * 1100));
              return (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={i === curve.length - 2 ? 3.5 : 2.2}
                  fill={i === curve.length - 2 ? "#1d6fff" : "#ffffff"}
                />
              );
            })}
            <text x={183} y={173} textAnchor="middle" fill="#6e6e6e" fontSize="10" fontFamily="var(--font-mono)">
              Coverage (0.1 → 1.0)
            </text>
            <text
              x={14}
              y={88}
              textAnchor="middle"
              fill="#6e6e6e"
              fontSize="10"
              fontFamily="var(--font-mono)"
              transform="rotate(-90 14 88)"
            >
              Risk
            </text>
          </svg>

          {stats && (
            <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-mid)", marginTop: 12 }}>
              Dataset: {benchmarks.source_dataset}
              <br />
              {stats.num_issues} issues · {stats.num_trajectories} trajectories · {stats.num_step_records.toLocaleString()} steps · {stats.num_repos} repos
            </div>
          )}
        </section>

        {/* Pencil-Ruled 4-Way Equal Token Cap Table */}
        <section className="panel">
          <h3 className="panel-title">
            Equal Token Cap (40k) — Offline Rollout Replay{" "}
            <span className="mono" style={{ fontSize: "0.76rem", color: "var(--pencil-mid)", fontWeight: 400 }}>
              (cap {(benchmarks.token_budget ?? 40000).toLocaleString()} tok)
            </span>
          </h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Policy</th>
                  <th>Clean-Pass</th>
                  <th>Regression</th>
                  <th>Mean Steps</th>
                  <th>Mean Tokens</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(fourWay).map(([key, s]) => (
                  <tr key={key} className={key === "foresight_tree_search" ? "highlight" : ""}>
                    <td>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                        {key === "foresight_tree_search" && <span className="fremen-dot" />}
                        {POLICY_LABELS[key] ?? key}
                      </span>
                    </td>
                    <td className="mono">{(s.clean_pass_rate * 100).toFixed(2)}%</td>
                    <td className="mono">{(s.regression_rate * 100).toFixed(2)}%</td>
                    <td className="mono">{s.mean_steps.toFixed(2)}</td>
                    <td className="mono">{Math.round(s.mean_tokens_used).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p style={{ margin: "10px 0 0", fontSize: "0.76rem", color: "var(--pencil-mid)" }}>
            Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent&apos;s subsequent steps would change after a veto or backtrack.
          </p>

          {benchmarks.bootstrap_ci?.paired_deltas && (
            <div style={{ marginTop: 14, paddingTop: 10, borderTop: "1px solid var(--pencil-faint)" }}>
              <div className="field-label" style={{ marginBottom: 6 }}>
                Paired Bootstrap Δ (B = {benchmarks.bootstrap_ci.n_resamples.toLocaleString()}, N = {benchmarks.bootstrap_ci.num_issues})
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Comparison</th>
                      <th>Clean-Pass Δ (95% CI, p)</th>
                      <th>Regression Δ (95% CI, p)</th>
                      <th>Tokens Δ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(benchmarks.bootstrap_ci.paired_deltas).map(([pair, d]) => (
                      <tr key={pair}>
                        <td className="mono" style={{ fontSize: "0.72rem" }}>{formatPairedDeltaLabel(pair)}</td>
                        <td className="mono" style={{ fontSize: "0.72rem" }}>
                          {(d.clean_pass.delta * 100 >= 0 ? "+" : "")}
                          {(d.clean_pass.delta * 100).toFixed(2)}pp [{(d.clean_pass.ci95[0] * 100).toFixed(2)}, {(d.clean_pass.ci95[1] * 100).toFixed(2)}] (p={d.clean_pass.p_value.toFixed(3)})
                        </td>
                        <td className="mono" style={{ fontSize: "0.72rem" }}>
                          {(d.regression.delta * 100 >= 0 ? "+" : "")}
                          {(d.regression.delta * 100).toFixed(2)}pp [{(d.regression.ci95[0] * 100).toFixed(2)}, {(d.regression.ci95[1] * 100).toFixed(2)}] (p={d.regression.p_value.toFixed(3)})
                        </td>
                        <td className="mono" style={{ fontSize: "0.72rem" }}>
                          {d.mean_tokens
                            ? `${d.mean_tokens.delta >= 0 ? "+" : ""}${Math.round(d.mean_tokens.delta).toLocaleString()}`
                            : `${d.mean_steps.delta >= 0 ? "+" : ""}${d.mean_steps.delta.toFixed(1)} steps`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {benchmarks.scaling_curve?.points && benchmarks.scaling_curve.points.length > 0 && (
            <div style={{ marginTop: 14, paddingTop: 10, borderTop: "1px solid var(--pencil-faint)" }}>
              <div className="field-label" style={{ marginBottom: 6 }}>
                Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM)
              </div>
              <div className="mono" style={{ fontSize: "0.74rem", color: "var(--pencil-light)" }}>
                {benchmarks.scaling_curve.points
                  .map(
                    (pt) =>
                      `${pt.scale_issues} issues (${pt.num_steps.toLocaleString()} steps): AUROC ${pt.loro_auroc.toFixed(4)} · ECE ${pt.ece.toFixed(4)}`
                  )
                  .join("  →  ")}
              </div>
            </div>
          )}

          <div style={{ marginTop: 18, paddingTop: 12, borderTop: "1px solid var(--pencil-faint)", fontSize: "0.82rem", display: "flex", gap: 18, flexWrap: "wrap" }}>
            <a
              href="https://github.com/ConcreteSky/foresight-engine/blob/main/docs/TECHNICAL_REPORT.md"
              target="_blank"
              rel="noreferrer"
            >
              Technical write-up ↗
            </a>
            <a
              href="https://github.com/ConcreteSky/foresight-engine/blob/main/docs/ERROR_ANALYSIS.md"
              target="_blank"
              rel="noreferrer"
            >
              Error Analysis &amp; Taxonomy ↗
            </a>
          </div>
        </section>
      </div>
    </div>
  );
};

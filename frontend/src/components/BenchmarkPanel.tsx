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

const PAIRED_DELTA_ORDER = [
  "foresight_tree_search - strong_heuristic",
  "foresight_tree_search - matched_token_best_of_n",
  "depth1_prm - matched_token_best_of_n",
  "foresight_tree_search - depth1_prm",
];

export function formatPValue(p: number): string {
  if (p < 0.001) return "p < 0.001";
  return `p = ${p.toFixed(3)}`;
}

function formatPairedDeltaLabel(pair: string): string {
  return pair
    .split(" - ")
    .map((part) => DELTA_POLICY_LABELS[part.trim()] ?? part.trim())
    .join(" − ");
}

function interpolateSelectiveRisk(
  curve: Array<{ coverage: number; selective_risk: number }>,
  targetCoverage: number
): number {
  if (!curve.length) return 0;
  const sorted = [...curve].sort((a, b) => a.coverage - b.coverage);
  if (targetCoverage <= sorted[0].coverage) return sorted[0].selective_risk;
  if (targetCoverage >= sorted[sorted.length - 1].coverage) {
    return sorted[sorted.length - 1].selective_risk;
  }
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i];
    const b = sorted[i + 1];
    if (targetCoverage >= a.coverage && targetCoverage <= b.coverage) {
      const span = b.coverage - a.coverage;
      if (span <= 0) return a.selective_risk;
      const t = (targetCoverage - a.coverage) / span;
      return a.selective_risk + t * (b.selective_risk - a.selective_risk);
    }
  }
  return sorted[sorted.length - 1].selective_risk;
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
  const strongHeuristicSummary = fourWay.strong_heuristic;
  const bestOfNSummary = fourWay.matched_token_best_of_n;
  const curve = [...(cal.risk_coverage_curve ?? [])].sort((a, b) => a.coverage - b.coverage);

  const numReposLabel = stats ? stats.num_repos.toLocaleString() : "—";
  const numIssuesLabel = stats ? stats.num_issues.toLocaleString() : "—";
  const tokenCapK = benchmarks.token_budget ? Math.round(benchmarks.token_budget / 1000) : null;

  let regressionSubtitle = tokenCapK ? `Offline ${tokenCapK}k-cap replay` : "Offline equal-token replay";
  if (strongHeuristicSummary && bestOfNSummary) {
    regressionSubtitle = `vs. ${(strongHeuristicSummary.regression_rate * 100).toFixed(2)}% Strong Heuristic (strongest) · ${(bestOfNSummary.regression_rate * 100).toFixed(2)}% Best-of-N`;
  } else if (strongHeuristicSummary) {
    regressionSubtitle = `vs. ${(strongHeuristicSummary.regression_rate * 100).toFixed(2)}% Strong Heuristic (strongest)`;
  } else if (bestOfNSummary) {
    regressionSubtitle = `vs. ${(bestOfNSummary.regression_rate * 100).toFixed(2)}% Best-of-N`;
  }

  // Responsive SVG Risk-Coverage Chart geometry
  const vbWidth = 460;
  const vbHeight = 250;
  const plotLeft = 64;
  const plotRight = 436;
  const plotTop = 22;
  const plotBottom = 196;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;

  const rawMaxRisk = curve.reduce((acc, pt) => Math.max(acc, pt.selective_risk), 0.05);
  const rawMaxRiskPct = rawMaxRisk * 100;
  const yStepPct = rawMaxRiskPct <= 6 ? 2 : rawMaxRiskPct <= 15 ? 5 : 10;
  const maxRiskPct = Math.max(yStepPct, Math.ceil(rawMaxRiskPct / yStepPct) * yStepPct);
  const maxRisk = maxRiskPct / 100;

  const yTicksPct: number[] = [];
  for (let pct = 0; pct <= maxRiskPct; pct += yStepPct) {
    yTicksPct.push(pct);
  }
  const xTicksPct = [20, 40, 60, 80, 100];

  const xForCov = (cov: number) => plotLeft + Math.max(0, Math.min(1, cov)) * plotW;
  const yForRisk = (risk: number) =>
    plotBottom - Math.max(0, Math.min(1, risk / maxRisk)) * plotH;

  const svgPoints = curve
    .map((pt) => `${xForCov(pt.coverage).toFixed(1)},${yForRisk(pt.selective_risk).toFixed(1)}`)
    .join(" ");

  const operatingCoverage = Math.max(0, Math.min(1, 1 - cal.fork_rate));
  const operatingRisk = interpolateSelectiveRisk(curve, operatingCoverage);
  const opX = xForCov(operatingCoverage);
  const opY = yForRisk(operatingRisk);

  const pairedDeltaEntries = benchmarks.bootstrap_ci?.paired_deltas
    ? Object.entries(benchmarks.bootstrap_ci.paired_deltas).sort(([a], [b]) => {
        const idxA = PAIRED_DELTA_ORDER.indexOf(a);
        const idxB = PAIRED_DELTA_ORDER.indexOf(b);
        const rankA = idxA === -1 ? PAIRED_DELTA_ORDER.length : idxA;
        const rankB = idxB === -1 ? PAIRED_DELTA_ORDER.length : idxB;
        return rankA - rankB;
      })
    : [];

  return (
    <div>
      <p className="bench-intro">
        This benchmark measures pre-commit risk scoring across {numReposLabel} held-out repositories
        and compares four policies under an equal {tokenCapK}k-token cap across {numIssuesLabel} issues.
        Results come from an offline replay of recorded runs, not a live agent whose future steps
        adapt after a veto or fork.
      </p>

      {/* 4-KPI Row */}
      <div className="kpi-row">
        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">Cross-Repo LORO AUROC</div>
          <div
            className="metric-cell-val"
            style={{ fontSize: "1.125rem", display: "flex", alignItems: "center", gap: 8 }}
          >
            <span className="fremen-dot" />
            <span>{cal.overall_auroc.toFixed(4)}</span>
          </div>
          <div className="mono kpi-subtitle">
            {numReposLabel} repos (10-fold repo-disjoint) · {numIssuesLabel} issues
          </div>
        </div>

        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">Veto Precision</div>
          <div className="metric-cell-val" style={{ fontSize: "1.125rem" }}>
            {(cal.veto_precision * 100).toFixed(2)}%
          </div>
          <div className="mono kpi-subtitle">
            Fork rate {(cal.fork_rate * 100).toFixed(2)}% (≤ 15% cap)
          </div>
        </div>

        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">False-Veto Rate on Wins</div>
          <div className="metric-cell-val" style={{ fontSize: "1.125rem" }}>
            {((cal.false_veto_rate_on_pass ?? 0) * 100).toFixed(2)}%
          </div>
          <div className="mono kpi-subtitle">
            δ_veto {cal.delta_veto.toFixed(4)} · σ_fork {cal.sigma_fork.toFixed(4)}
          </div>
        </div>

        <div className="panel" style={{ padding: 16 }}>
          <div className="metric-cell-label">Foresight Regression Rate</div>
          <div className="metric-cell-val" style={{ fontSize: "1.125rem" }}>
            {foresightSummary ? `${(foresightSummary.regression_rate * 100).toFixed(2)}%` : "—"}
          </div>
          <div className="mono kpi-subtitle">{regressionSubtitle}</div>
        </div>
      </div>

      <div className="bench-split">
        {/* Selective Risk-Coverage Curve */}
        <section className="panel">
          <h3 className="panel-title">Selective Risk-Coverage Curve (LORO)</h3>
          <svg
            width="100%"
            viewBox={`0 0 ${vbWidth} ${vbHeight}`}
            role="img"
            aria-label="Selective Risk-Coverage Curve showing selective risk percentage versus coverage percentage"
            style={{
              display: "block",
              background: "#232428",
              border: "1px solid var(--pencil-faint)",
              borderRadius: 2,
            }}
          >
            {/* Horizontal gridlines & Y-axis ticks */}
            {yTicksPct.map((pct) => {
              const y = yForRisk(pct / 100);
              return (
                <g key={`y-${pct}`}>
                  {pct > 0 && (
                    <line
                      x1={plotLeft}
                      y1={y}
                      x2={plotRight}
                      y2={y}
                      stroke="#2f3137"
                      strokeWidth={1}
                    />
                  )}
                  <line x1={plotLeft - 4} y1={y} x2={plotLeft} y2={y} stroke="#4e5058" />
                  <text
                    x={plotLeft - 8}
                    y={y + 4}
                    textAnchor="end"
                    fill="#b5bac1"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {pct}%
                  </text>
                </g>
              );
            })}

            {/* X-axis ticks */}
            {xTicksPct.map((pct) => {
              const x = xForCov(pct / 100);
              return (
                <g key={`x-${pct}`}>
                  <line x1={x} y1={plotBottom} x2={x} y2={plotBottom + 4} stroke="#4e5058" />
                  <text
                    x={x}
                    y={plotBottom + 18}
                    textAnchor="middle"
                    fill="#b5bac1"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                  >
                    {pct}%
                  </text>
                </g>
              );
            })}

            {/* Axes */}
            <line x1={plotLeft} y1={plotBottom} x2={plotRight} y2={plotBottom} stroke="#4e5058" />
            <line x1={plotLeft} y1={plotTop} x2={plotLeft} y2={plotBottom} stroke="#4e5058" />

            {/* Operating point vertical reference (1 - fork_rate) */}
            <line
              x1={opX}
              y1={plotTop}
              x2={opX}
              y2={plotBottom}
              stroke="#6b7280"
              strokeDasharray="4 3"
            />
            <text
              x={opX - 6}
              y={plotTop + 12}
              textAnchor="end"
              fill="#dbdee1"
              fontSize="12"
              fontFamily="var(--font-mono)"
            >
              Operating point ({(operatingCoverage * 100).toFixed(1)}%)
            </text>

            {/* Curve */}
            {svgPoints && (
              <polyline fill="none" stroke="#dbdee1" strokeWidth={2} points={svgPoints} />
            )}

            {/* Sampled curve points */}
            {curve.map((pt, i) => (
              <circle
                key={i}
                cx={xForCov(pt.coverage)}
                cy={yForRisk(pt.selective_risk)}
                r={2.5}
                fill="#ffffff"
              />
            ))}

            {/* Highlighted operating point dot matching 1 - cal.fork_rate */}
            <circle
              cx={opX}
              cy={opY}
              r={5}
              fill="#1d6fff"
              stroke="#ffffff"
              strokeWidth={1.5}
            />

            {/* Axis Titles with Units */}
            <text
              x={(plotLeft + plotRight) / 2}
              y={vbHeight - 10}
              textAnchor="middle"
              fill="#dbdee1"
              fontSize="12"
              fontFamily="var(--font-sans)"
            >
              Coverage (% of steps accepted without fork)
            </text>
            <text
              x={16}
              y={(plotTop + plotBottom) / 2}
              textAnchor="middle"
              fill="#dbdee1"
              fontSize="12"
              fontFamily="var(--font-sans)"
              transform={`rotate(-90 16 ${(plotTop + plotBottom) / 2})`}
            >
              Selective risk (% misclassified)
            </text>
          </svg>

          <p className="chart-caption">
            Lower selective risk at higher coverage means the model flags uncertain edits more
            accurately before running tests.
          </p>

          {stats && (
            <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-mid)", marginTop: 12 }}>
              Dataset: {benchmarks.source_dataset}
              <br />
              {stats.num_issues} issues · {stats.num_trajectories} trajectories ·{" "}
              {stats.num_step_records.toLocaleString()} steps · {stats.num_repos} repos
            </div>
          )}
        </section>

        {/* 4-Way Equal Token Cap Table */}
        <section className="panel">
          <h3 className="panel-title">
            Equal Token Cap {tokenCapK ? `(${tokenCapK}k)` : ""} — Offline Rollout Replay{" "}
            {benchmarks.token_budget != null && (
              <span className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-mid)", fontWeight: 400 }}>
                (cap {benchmarks.token_budget.toLocaleString()} tok)
              </span>
            )}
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
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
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

          <p style={{ margin: "12px 0 0", fontSize: "0.75rem", color: "var(--pencil-mid)" }}>
            Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories
            offline; it is an offline proxy and does not capture how a live agent&apos;s subsequent
            steps would change after a veto or backtrack.
          </p>

          {pairedDeltaEntries.length > 0 && benchmarks.bootstrap_ci && (
            <details className="statistical-details">
              <summary className="details-summary">Statistical details</summary>
              <div className="statistical-details-body">
                <div className="field-label" style={{ marginBottom: 8 }}>
                  Paired Bootstrap Δ (B = {benchmarks.bootstrap_ci.n_resamples.toLocaleString()}, N ={" "}
                  {benchmarks.bootstrap_ci.num_issues})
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
                      {pairedDeltaEntries.map(([pair, d]) => (
                        <tr key={pair}>
                          <td className="mono" style={{ fontSize: "0.75rem" }}>
                            {formatPairedDeltaLabel(pair)}
                          </td>
                          <td className="mono" style={{ fontSize: "0.75rem" }}>
                            {d.clean_pass.delta * 100 >= 0 ? "+" : ""}
                            {(d.clean_pass.delta * 100).toFixed(2)}pp [
                            {(d.clean_pass.ci95[0] * 100).toFixed(2)},{" "}
                            {(d.clean_pass.ci95[1] * 100).toFixed(2)}] (
                            {formatPValue(d.clean_pass.p_value)})
                          </td>
                          <td className="mono" style={{ fontSize: "0.75rem" }}>
                            {d.regression.delta * 100 >= 0 ? "+" : ""}
                            {(d.regression.delta * 100).toFixed(2)}pp [
                            {(d.regression.ci95[0] * 100).toFixed(2)},{" "}
                            {(d.regression.ci95[1] * 100).toFixed(2)}] (
                            {formatPValue(d.regression.p_value)})
                          </td>
                          <td className="mono" style={{ fontSize: "0.75rem" }}>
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
            </details>
          )}

          {benchmarks.scaling_curve?.points && benchmarks.scaling_curve.points.length > 0 && (
            <div style={{ marginTop: 16, paddingTop: 12, borderTop: "1px solid var(--pencil-faint)" }}>
              <div className="field-label" style={{ marginBottom: 8 }}>
                Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM)
              </div>
              <div className="mono" style={{ fontSize: "0.75rem", color: "var(--pencil-light)" }}>
                {benchmarks.scaling_curve.points
                  .map(
                    (pt) =>
                      `${pt.scale_issues} issues (${pt.num_steps.toLocaleString()} steps): AUROC ${pt.loro_auroc.toFixed(4)} · ECE ${pt.ece.toFixed(4)}`
                  )
                  .join("  →  ")}
              </div>
            </div>
          )}

          <div
            style={{
              marginTop: 16,
              paddingTop: 12,
              borderTop: "1px solid var(--pencil-faint)",
              fontSize: "0.875rem",
              display: "flex",
              gap: 16,
              flexWrap: "wrap",
            }}
          >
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

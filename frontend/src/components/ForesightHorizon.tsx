import React, { useEffect, useMemo, useState } from "react";
import type { TrajectoryTree, TreeNode } from "../api/client";

const FALLBACK_EXPLANATION =
  "No specific risk signal; the decision comes from the overall model score.";
const MAX_MILESTONES_PER_BRANCH = 7;

export interface ForesightHorizonProps {
  trajectory: TrajectoryTree;
}

interface MilestoneNode {
  node: TreeNode;
  collapsedBefore: number;
}

interface BranchLane {
  rolloutId: string;
  resolved: boolean;
  totalSteps: number;
  milestones: MilestoneNode[];
}

function formatExplanation(explanation?: string[] | string | null): string {
  if (Array.isArray(explanation)) {
    const sentences = explanation
      .map((item) => String(item).trim())
      .filter(Boolean)
      .slice(0, 2);
    return sentences.length > 0 ? sentences.join(" ") : FALLBACK_EXPLANATION;
  }
  if (typeof explanation === "string") {
    const trimmed = explanation.trim();
    return trimmed.length > 0 ? trimmed : FALLBACK_EXPLANATION;
  }
  return FALLBACK_EXPLANATION;
}

function pickEvenly(indices: number[], count: number): number[] {
  if (count <= 0 || indices.length === 0) return [];
  if (indices.length <= count) return indices;
  if (count === 1) return [indices[Math.floor(indices.length / 2)]];
  const chosen: number[] = [];
  for (let i = 0; i < count; i += 1) {
    const pos = Math.round((i * (indices.length - 1)) / (count - 1));
    const candidate = indices[pos];
    if (!chosen.includes(candidate)) {
      chosen.push(candidate);
    }
  }
  return chosen;
}

function compressBranchSteps(sortedSteps: TreeNode[]): MilestoneNode[] {
  const total = sortedSteps.length;
  if (total === 0) return [];
  if (total === 1) {
    return [{ node: sortedSteps[0], collapsedBefore: 0 }];
  }

  const middleDecisionIndices: number[] = [];
  for (let i = 1; i < total - 1; i += 1) {
    if (sortedSteps[i].gate_action.toUpperCase() !== "COMMIT") {
      middleDecisionIndices.push(i);
    }
  }

  let keptIndices: number[];
  const middleLimit = MAX_MILESTONES_PER_BRANCH - 2;
  if (middleDecisionIndices.length <= middleLimit) {
    keptIndices = [0, ...middleDecisionIndices, total - 1];
  } else {
    const highPriority = middleDecisionIndices.filter((idx) => {
      const action = sortedSteps[idx].gate_action.toUpperCase();
      return action === "VETO" || action === "BACKTRACK";
    });
    const secondary = middleDecisionIndices.filter((idx) => {
      const action = sortedSteps[idx].gate_action.toUpperCase();
      return action !== "VETO" && action !== "BACKTRACK";
    });

    const pickedHigh = pickEvenly(highPriority, middleLimit);
    const remainingSlots = Math.max(0, middleLimit - pickedHigh.length);
    const pickedSecondary = pickEvenly(secondary, remainingSlots);
    const middlePicked = [...pickedHigh, ...pickedSecondary].sort((a, b) => a - b);
    keptIndices = [0, ...middlePicked, total - 1];
  }

  return keptIndices.map((stepPosition, idx) => ({
    node: sortedSteps[stepPosition],
    collapsedBefore: idx === 0 ? 0 : stepPosition - keptIndices[idx - 1] - 1,
  }));
}

function getDecisionBadgeStyle(action: string): {
  className: string;
  style?: React.CSSProperties;
} {
  if (action === "VETO") {
    return { className: "tag veto" };
  }
  if (action === "FORK") {
    return {
      className: "tag",
      style: {
        borderColor: "#1d6fff",
        color: "#ffffff",
        background: "rgba(29, 111, 255, 0.16)",
      },
    };
  }
  if (action === "BACKTRACK") {
    return {
      className: "tag",
      style: {
        borderStyle: "dashed",
        borderColor: "var(--pencil-light)",
        color: "#ffffff",
      },
    };
  }
  return { className: "tag commit" };
}

export const ForesightHorizon: React.FC<ForesightHorizonProps> = React.memo(({ trajectory }) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  useEffect(() => {
    setSelectedNodeId(null);
  }, [trajectory.instance_id]);

  const layout = useMemo(() => {
    const byRollout = new Map<string, TreeNode[]>();
    for (const node of trajectory.nodes) {
      const list = byRollout.get(node.rollout_id);
      if (list) {
        list.push(node);
      } else {
        byRollout.set(node.rollout_id, [node]);
      }
    }

    const branches: BranchLane[] = Array.from(byRollout.entries())
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([rolloutId, nodes]) => {
        const sorted = [...nodes].sort((a, b) => a.step_idx - b.step_idx);
        const resolved = sorted.some((n) => n.ground_truth_resolved === true);
        return {
          rolloutId,
          resolved,
          totalSteps: sorted.length,
          milestones: compressBranchSteps(sorted),
        };
      });

    const maxMilestones = Math.max(1, ...branches.map((b) => b.milestones.length));
    const rootX = 72;
    const rootHalfWidth = 52;
    const firstNodeX = 212;
    const colSpacing = maxMilestones <= 4 ? 136 : 122;
    const laneSpacing = 92;
    const padTop = 44;
    const padBottom = 42;
    const nodeRadius = 17;
    const outcomePillOffset = 46;
    const outcomePillWidth = 104;

    const width = Math.max(
      560,
      firstNodeX + Math.max(0, maxMilestones - 1) * colSpacing + outcomePillOffset + outcomePillWidth + 28
    );
    const height = Math.max(
      150,
      padTop + Math.max(0, branches.length - 1) * laneSpacing + padBottom
    );
    const rootY =
      branches.length > 0 ? padTop + ((branches.length - 1) * laneSpacing) / 2 : height / 2;

    return {
      branches,
      rootX,
      rootHalfWidth,
      rootY,
      firstNodeX,
      colSpacing,
      laneSpacing,
      padTop,
      nodeRadius,
      outcomePillOffset,
      outcomePillWidth,
      width,
      height,
    };
  }, [trajectory]);

  const selectedNode = useMemo(
    () => trajectory.nodes.find((n) => n.node_id === selectedNodeId) ?? null,
    [trajectory.nodes, selectedNodeId]
  );

  const selectedDecision = selectedNode ? selectedNode.gate_action.toUpperCase() : "";
  const selectedBadge = selectedNode ? getDecisionBadgeStyle(selectedDecision) : null;
  const selectedDiff =
    selectedNode && typeof selectedNode.diff_excerpt === "string"
      ? selectedNode.diff_excerpt.trim()
      : "";

  return (
    <section className="panel horizon-panel" aria-label="Example Branching Tree">
      <div className="horizon-header">
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "baseline", gap: 8 }}>
          <strong className="mono" style={{ fontSize: "1.15rem", color: "var(--ink-white)" }}>
            {trajectory.instance_id}
          </strong>
          <span style={{ fontSize: "0.875rem", color: "var(--pencil-mid)" }}>
            {trajectory.repo} · {layout.branches.length} rollout
            {layout.branches.length === 1 ? "" : "s"}
          </span>
        </div>

        <div className="horizon-legend" aria-label="Tree legend">
          <span className="horizon-legend-item">
            <span
              style={{
                width: 14,
                height: 2,
                background: "#a78bfa",
                display: "inline-block",
                borderRadius: 1,
              }}
            />
            Resolved path
          </span>
          <span className="horizon-legend-item">
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: "50%",
                background: "#1d6fff",
                display: "inline-block",
              }}
            />
            Forked
          </span>
          <span className="horizon-legend-item">
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: "50%",
                border: "1.5px dashed #ef4444",
                background: "#3b1111",
                display: "inline-block",
              }}
            />
            Vetoed
          </span>
          <span className="horizon-legend-item">
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: "50%",
                background: "#80848e",
                display: "inline-block",
              }}
            />
            Commit
          </span>
        </div>
      </div>

      {layout.branches.length === 0 ? (
        <p style={{ margin: 0, fontSize: "0.95rem", color: "var(--pencil-mid)" }}>
          No example steps available for this issue.
        </p>
      ) : (
        <div className="horizon-scroll">
          <svg
            role="img"
            aria-label="Example Branching Tree"
            width={layout.width}
            height={layout.height}
            style={{ display: "block" }}
          >
            {/* Root-to-branch cubic Bézier curves */}
            {layout.branches.map((branch, branchIdx) => {
              const laneY = layout.padTop + branchIdx * layout.laneSpacing;
              const startX = layout.rootX + layout.rootHalfWidth;
              const endX = layout.firstNodeX - layout.nodeRadius;
              const midX = (startX + endX) / 2;
              const d = `M ${startX} ${layout.rootY} C ${midX} ${layout.rootY}, ${midX} ${laneY}, ${endX} ${laneY}`;
              const firstAction = branch.milestones[0]?.node.gate_action.toUpperCase();
              const isFirstVeto = firstAction === "VETO";
              const stroke = isFirstVeto
                ? "#ef4444"
                : branch.resolved
                  ? "#a78bfa"
                  : "#80848e";

              return (
                <path
                  key={`root-edge-${branch.rolloutId}`}
                  d={d}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={branch.resolved || isFirstVeto ? 2.2 : 1.6}
                  strokeDasharray={isFirstVeto ? "5 4" : undefined}
                />
              );
            })}

            {/* Intra-branch connectors, collapsed step counts, and outcome connectors */}
            {layout.branches.map((branch, branchIdx) => {
              const laneY = layout.padTop + branchIdx * layout.laneSpacing;
              const lastIdx = branch.milestones.length - 1;
              const lastX = layout.firstNodeX + lastIdx * layout.colSpacing;
              const pillX = lastX + layout.outcomePillOffset;

              return (
                <g key={`branch-connectors-${branch.rolloutId}`}>
                  {branch.milestones.map((milestone, mIdx) => {
                    if (mIdx === 0) return null;
                    const prevX = layout.firstNodeX + (mIdx - 1) * layout.colSpacing;
                    const currX = layout.firstNodeX + mIdx * layout.colSpacing;
                    const x1 = prevX + layout.nodeRadius;
                    const x2 = currX - layout.nodeRadius;
                    const targetAction = milestone.node.gate_action.toUpperCase();
                    const isVetoEdge = targetAction === "VETO";
                    const stroke = isVetoEdge
                      ? "#ef4444"
                      : branch.resolved
                        ? "#a78bfa"
                        : "#80848e";
                    const midX = (x1 + x2) / 2;

                    return (
                      <g key={`seg-${branch.rolloutId}-${milestone.node.node_id}`}>
                        <line
                          x1={x1}
                          y1={laneY}
                          x2={x2}
                          y2={laneY}
                          stroke={stroke}
                          strokeWidth={branch.resolved || isVetoEdge ? 2.2 : 1.6}
                          strokeDasharray={isVetoEdge ? "5 4" : undefined}
                        />
                        {milestone.collapsedBefore > 0 && (
                          <g>
                            <title>
                              {milestone.collapsedBefore} intermediate commit{" "}
                              {milestone.collapsedBefore === 1 ? "step" : "steps"} collapsed
                            </title>
                            <rect
                              x={midX - 26}
                              y={laneY - 12}
                              width={52}
                              height={24}
                              rx={12}
                              fill="#1e1f22"
                              stroke="#4e5058"
                              strokeWidth={1}
                            />
                            <text
                              x={midX}
                              y={laneY + 4}
                              textAnchor="middle"
                              fill="#d1d5db"
                              fontSize={12}
                              fontFamily="var(--font-mono)"
                            >
                              ··· {milestone.collapsedBefore}
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  })}

                  {/* Connector to final outcome pill */}
                  <line
                    x1={lastX + layout.nodeRadius}
                    y1={laneY}
                    x2={pillX}
                    y2={laneY}
                    stroke={branch.resolved ? "#a78bfa" : "#80848e"}
                    strokeWidth={branch.resolved ? 2.2 : 1.6}
                  />

                  <g transform={`translate(${pillX}, ${laneY})`}>
                    <rect
                      x={0}
                      y={-14}
                      width={layout.outcomePillWidth}
                      height={28}
                      rx={14}
                      fill={branch.resolved ? "rgba(167, 139, 250, 0.16)" : "#2b2d31"}
                      stroke={branch.resolved ? "#a78bfa" : "#4e5058"}
                      strokeWidth={1.4}
                    />
                    <text
                      x={layout.outcomePillWidth / 2}
                      y={4.5}
                      textAnchor="middle"
                      fill={branch.resolved ? "#f3f4f6" : "#d1d5db"}
                      fontSize={12.5}
                      fontWeight={branch.resolved ? 600 : 500}
                      fontFamily="var(--font-sans)"
                    >
                      {branch.resolved ? "✓ Resolved" : "✗ Failed"}
                    </text>
                  </g>
                </g>
              );
            })}

            {/* Root node ("Issue Start") */}
            <g transform={`translate(${layout.rootX}, ${layout.rootY})`}>
              <rect
                x={-layout.rootHalfWidth}
                y={-16}
                width={layout.rootHalfWidth * 2}
                height={32}
                rx={16}
                fill="#1e1f22"
                stroke="#80848e"
                strokeWidth={1.6}
              />
              <text
                x={0}
                y={4.5}
                textAnchor="middle"
                fill="#f3f4f6"
                fontSize={12.5}
                fontWeight={600}
                fontFamily="var(--font-sans)"
              >
                Issue Start
              </text>
            </g>

            {/* Milestone nodes */}
            {layout.branches.map((branch, branchIdx) => {
              const laneY = layout.padTop + branchIdx * layout.laneSpacing;
              return branch.milestones.map((milestone, mIdx) => {
                const { node } = milestone;
                const nx = layout.firstNodeX + mIdx * layout.colSpacing;
                const action = node.gate_action.toUpperCase();
                const isVeto = action === "VETO";
                const isFork = action === "FORK";
                const isBacktrack = action === "BACKTRACK";
                const isSelected = node.node_id === selectedNodeId;

                const fill = isVeto
                  ? "#3b1111"
                  : isFork
                    ? "#132544"
                    : branch.resolved
                      ? "#2b2144"
                      : "#2b2d31";
                const stroke = isSelected
                  ? "#ffffff"
                  : isVeto
                    ? "#ef4444"
                    : isFork
                      ? "#1d6fff"
                      : isBacktrack
                        ? "#b5bac1"
                        : branch.resolved
                          ? "#a78bfa"
                          : "#80848e";

                const selectThisNode = () => setSelectedNodeId(node.node_id);

                return (
                  <g
                    key={node.node_id}
                    className="tree-node-interactive"
                    transform={`translate(${nx}, ${laneY})`}
                    tabIndex={0}
                    role="button"
                    aria-pressed={isSelected}
                    aria-label={`Step ${node.step_idx + 1}: ${action} — ${node.action_summary}`}
                    data-testid={`tree-node-${node.node_id}`}
                    onClick={selectThisNode}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        selectThisNode();
                      }
                    }}
                    style={{ cursor: "pointer" }}
                  >
                    {isSelected && (
                      <circle
                        r={layout.nodeRadius + 5}
                        fill="none"
                        stroke="#ffffff"
                        strokeWidth={1.5}
                        opacity={0.85}
                      />
                    )}
                    <circle
                      r={layout.nodeRadius}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={isSelected ? 2.6 : isVeto || isFork || branch.resolved ? 2 : 1.6}
                      strokeDasharray={isVeto || isBacktrack ? "4 2" : undefined}
                    />
                    <text
                      y={4.5}
                      textAnchor="middle"
                      fill="#f3f4f6"
                      fontSize={12.5}
                      fontWeight={600}
                      fontFamily="var(--font-mono)"
                    >
                      S{node.step_idx + 1}
                    </text>

                    {(isVeto || isFork || isBacktrack) && (
                      <text
                        y={35}
                        textAnchor="middle"
                        fill={isVeto ? "#f87171" : isFork ? "#60a5fa" : "#d1d5db"}
                        fontSize={12.5}
                        fontWeight={700}
                        fontFamily="var(--font-mono)"
                      >
                        {action}
                      </text>
                    )}
                  </g>
                );
              });
            })}
          </svg>
        </div>
      )}

      {/* Selected Step card */}
      <div className="selected-step-card" data-testid="selected-step-card" aria-label="Selected Step">
        {!selectedNode ? (
          <div>
            <span className="field-label" style={{ margin: 0 }}>
              Selected Step
            </span>
            <p style={{ margin: "6px 0 0", fontSize: "0.92rem", color: "var(--pencil-light)" }}>
              Click or press Enter on any step node above to inspect its decision, plain-English
              explanation, diff, and scores.
            </p>
          </div>
        ) : (
          <div key={selectedNode.node_id}>
            <div className="selected-step-header">
              <strong className="mono" style={{ fontSize: "1rem", color: "var(--ink-white)" }}>
                Step {selectedNode.step_idx + 1}
              </strong>
              {selectedBadge && <span {...selectedBadge}>{selectedDecision}</span>}
              <span style={{ fontSize: "0.875rem", color: "var(--pencil-mid)" }}>
                {selectedNode.ground_truth_resolved ? "Resolved rollout" : "Failed rollout"}
              </span>
            </div>

            <p
              style={{
                margin: "8px 0 0",
                fontSize: "0.92rem",
                color: "var(--ink-body)",
                lineHeight: 1.55,
              }}
            >
              {formatExplanation(selectedNode.explanation)}
            </p>

            {selectedDiff.length > 0 && (
              <details className="selected-step-details">
                <summary
                  className="details-summary"
                  style={{ padding: "8px 12px", fontSize: "0.875rem" }}
                >
                  Show diff
                </summary>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: "0 12px 12px",
                    fontSize: "0.85rem",
                    color: "var(--pencil-bright)",
                    overflowX: "auto",
                    whiteSpace: "pre-wrap",
                    wordBreak: "break-word",
                  }}
                >
                  {selectedDiff}
                </pre>
              </details>
            )}

            <details className="selected-step-details">
              <summary
                className="details-summary"
                style={{ padding: "8px 12px", fontSize: "0.875rem" }}
              >
                Scores
              </summary>
              <div className="selected-step-scores">
                <div className="metric-cell">
                  <div className="metric-cell-label">p_pass</div>
                  <div className="metric-cell-val">{(selectedNode.p_pass * 100).toFixed(1)}%</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-cell-label">p_reg</div>
                  <div className="metric-cell-val">{(selectedNode.p_reg * 100).toFixed(1)}%</div>
                </div>
                <div className="metric-cell">
                  <div className="metric-cell-label">σ</div>
                  <div className="metric-cell-val">{selectedNode.sigma.toFixed(4)}</div>
                </div>
              </div>
            </details>
          </div>
        )}
      </div>
    </section>
  );
});

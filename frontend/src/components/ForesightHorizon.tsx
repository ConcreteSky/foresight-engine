import React, { useMemo } from "react";
import type { TrajectoryTree, TreeNode } from "../api/client";

interface ForesightHorizonProps {
  tree: TrajectoryTree;
  maxVisibleStep: number;
  selectedNodeId: string | null;
  onSelectNode: (node: TreeNode) => void;
}

interface PositionedNode {
  node: TreeNode;
  x: number;
  y: number;
}

function edgeStyle(node: TreeNode): { stroke: string; dash?: string; width: number } {
  if (node.branch_type === "cutoff_trap") {
    return { stroke: "#dc2626", dash: "5 4", width: 1.6 };
  }
  if (node.branch_type === "blind_spot") {
    return { stroke: "#6e6e6e", dash: "2 3", width: 1.5 };
  }
  if (node.ground_truth_resolved) {
    return { stroke: "#d4d4d4", width: 2.2 };
  }
  return { stroke: "#6e6e6e", width: 1.4 };
}

export const ForesightHorizon: React.FC<ForesightHorizonProps> = React.memo(
  ({ tree, maxVisibleStep, selectedNodeId, onSelectNode }) => {
    const layout = useMemo(() => {
      const rolloutIds = Array.from(new Set(tree.nodes.map((n) => n.rollout_id))).sort();
      const laneOf = new Map<string, number>();
      rolloutIds.forEach((rid, idx) => laneOf.set(rid, idx));

      const visible = tree.nodes.filter((n) => n.step_idx <= maxVisibleStep);
      const colSpacing = 116;
      const laneSpacing = 82;
      const padX = 62;
      const padY = 54;

      const positioned: PositionedNode[] = visible.map((node) => ({
        node,
        x: padX + node.step_idx * colSpacing,
        y: padY + (laneOf.get(node.rollout_id) ?? 0) * laneSpacing,
      }));

      const byId = new Map<string, PositionedNode>();
      positioned.forEach((p) => byId.set(p.node.node_id, p));

      const maxStep = Math.max(1, ...visible.map((n) => n.step_idx));
      const width = Math.max(700, padX * 2 + maxStep * colSpacing + 40);
      const height = Math.max(240, padY * 2 + Math.max(1, rolloutIds.length - 1) * laneSpacing + 40);

      return { positioned, byId, width, height, padX, colSpacing };
    }, [tree, maxVisibleStep]);

    return (
      <div className="panel" style={{ overflowX: "auto" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 12,
            flexWrap: "wrap",
            gap: 10,
          }}
        >
          <div>
            <strong className="mono" style={{ color: "var(--ink-white)" }}>
              {tree.instance_id}
            </strong>{" "}
            <span style={{ color: "var(--pencil-mid)", fontSize: "0.82rem" }}>
              ({tree.repo} · {tree.num_rollouts} rollouts)
            </span>
          </div>
          <div style={{ display: "flex", gap: 14, fontSize: "0.75rem", color: "var(--pencil-light)" }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className="fremen-dot" /> Passing Path
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className="crimson-dot" /> Cut-Off Trap
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className="pencil-dot" /> Blind Spot
            </span>
          </div>
        </div>

        <svg
          role="img"
          aria-label={`Foresight branching tree for ${tree.instance_id}`}
          width={layout.width}
          height={layout.height}
          style={{ display: "block", background: "#232428", border: "1px solid var(--pencil-faint)", borderRadius: 2 }}
        >
          {Array.from({ length: maxVisibleStep + 1 }).map((_, stepIdx) => {
            const x = layout.padX + stepIdx * layout.colSpacing;
            return (
              <g key={`step-col-${stepIdx}`}>
                <line
                  x1={x}
                  y1={24}
                  x2={x}
                  y2={layout.height - 14}
                  stroke="#383a40"
                  strokeDasharray="2 4"
                />
                <text
                  x={x}
                  y={16}
                  textAnchor="middle"
                  fill="#6e6e6e"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                >
                  S{stepIdx + 1}
                </text>
              </g>
            );
          })}

          {layout.positioned.map((pos) => {
            if (!pos.node.parent_id) return null;
            const parent = layout.byId.get(pos.node.parent_id);
            if (!parent) return null;
            const st = edgeStyle(pos.node);
            const midX = (parent.x + pos.x) / 2;
            const d = `M ${parent.x} ${parent.y} C ${midX} ${parent.y}, ${midX} ${pos.y}, ${pos.x} ${pos.y}`;
            return (
              <path
                key={`edge-${pos.node.node_id}`}
                d={d}
                fill="none"
                stroke={st.stroke}
                strokeWidth={st.width}
                strokeDasharray={st.dash}
              />
            );
          })}

          {layout.positioned.map((pos) => {
            const { node, x, y } = pos;
            const isSelected = node.node_id === selectedNodeId;
            const isCutoff = node.branch_type === "cutoff_trap";
            const isBlind = node.branch_type === "blind_spot";
            const stroke = isSelected
              ? "#1d6fff"
              : isCutoff
                ? "#dc2626"
                : node.ground_truth_resolved
                  ? "#ffffff"
                  : "#6e6e6e";

            return (
              <g
                key={node.node_id}
                className="tree-node-interactive"
                transform={`translate(${x}, ${y})`}
                tabIndex={0}
                role="button"
                aria-label={`Step ${node.step_idx + 1}: ${node.action_summary} (${node.gate_action}, ${Math.round(node.p_pass * 100)}% pass)`}
                onClick={() => onSelectNode(node)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectNode(node);
                  }
                }}
                style={{ cursor: "pointer" }}
                data-testid={`tree-node-${node.node_id}`}
              >
                {isBlind && (
                  <circle
                    r={17 + Math.min(14, node.sigma * 60)}
                    fill="none"
                    stroke="#383838"
                    strokeDasharray="2 3"
                  />
                )}
                <circle
                  r={isSelected ? 13 : 10.5}
                  fill="#2b2d31"
                  stroke={stroke}
                  strokeWidth={isSelected ? 2.4 : 1.5}
                  strokeDasharray={isCutoff ? "3 2" : undefined}
                />
                {node.ground_truth_resolved && (
                  <circle cx={0} cy={-16} r={2.5} fill="#1d6fff" />
                )}
                <text
                  y={3.5}
                  textAnchor="middle"
                  fill="#e5e5e5"
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                >
                  {Math.round(node.p_pass * 100)}
                </text>
                <text
                  y={23}
                  textAnchor="middle"
                  fill="#6e6e6e"
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                >
                  {node.gate_action}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    );
  }
);

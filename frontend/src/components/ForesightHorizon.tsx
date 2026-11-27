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
  lane: number;
}

const COLORS = {
  golden: "#22c55e",
  goldenStroke: "#f59e0b",
  cutoff: "#ef4444",
  blind: "#64748b",
  neutral: "#58a6ff",
};

function branchStroke(node: TreeNode): string {
  if (node.branch_type === "golden_path") return COLORS.golden;
  if (node.branch_type === "cutoff_trap") return COLORS.cutoff;
  if (node.branch_type === "blind_spot") return COLORS.blind;
  return COLORS.neutral;
}

export const ForesightHorizon: React.FC<ForesightHorizonProps> = React.memo(
  ({ tree, maxVisibleStep, selectedNodeId, onSelectNode }) => {
    const layout = useMemo(() => {
      const rolloutIds = Array.from(new Set(tree.nodes.map((n) => n.rollout_id))).sort();
      const laneOf = new Map<string, number>();
      rolloutIds.forEach((rid, idx) => laneOf.set(rid, idx));

      const visible = tree.nodes.filter((n) => n.step_idx <= maxVisibleStep);
      const colSpacing = 128;
      const laneSpacing = 88;
      const padX = 68;
      const padY = 58;

      const positioned: PositionedNode[] = visible.map((node) => {
        const lane = laneOf.get(node.rollout_id) ?? 0;
        return {
          node,
          x: padX + node.step_idx * colSpacing,
          y: padY + lane * laneSpacing,
          lane,
        };
      });

      const byId = new Map<string, PositionedNode>();
      positioned.forEach((p) => byId.set(p.node.node_id, p));

      const maxStep = Math.max(1, ...visible.map((n) => n.step_idx));
      const width = Math.max(720, padX * 2 + maxStep * colSpacing + 40);
      const height = Math.max(260, padY * 2 + Math.max(1, rolloutIds.length - 1) * laneSpacing + 40);

      return { positioned, byId, rolloutIds, width, height, padX, colSpacing };
    }, [tree, maxVisibleStep]);

    return (
      <div className="card" style={{ overflowX: "auto" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 10,
            flexWrap: "wrap",
            gap: 8,
          }}
        >
          <div>
            <strong className="mono">{tree.instance_id}</strong>{" "}
            <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
              ({tree.repo} · {tree.num_rollouts} real rollouts)
            </span>
          </div>
          <div style={{ display: "flex", gap: 8, fontSize: "0.75rem" }}>
            <span className="badge golden">Golden Path</span>
            <span className="badge cutoff">Cut-Off Trap</span>
            <span className="badge blind">Blind Spot (Fork)</span>
          </div>
        </div>

        <svg
          role="img"
          aria-label={`Foresight branching tree for ${tree.instance_id}`}
          width={layout.width}
          height={layout.height}
          style={{ display: "block", background: "#0b0e14", borderRadius: 6, border: "1px solid var(--border)" }}
        >
          {/* Step column guides */}
          {Array.from({ length: maxVisibleStep + 1 }).map((_, stepIdx) => {
            const x = layout.padX + stepIdx * layout.colSpacing;
            return (
              <g key={`step-col-${stepIdx}`}>
                <line
                  x1={x}
                  y1={24}
                  x2={x}
                  y2={layout.height - 16}
                  stroke="#1f2630"
                  strokeDasharray="3 4"
                />
                <text
                  x={x}
                  y={16}
                  textAnchor="middle"
                  fill="#8b949e"
                  fontSize="11"
                  fontFamily="var(--mono)"
                >
                  Step {stepIdx + 1}
                </text>
              </g>
            );
          })}

          {/* Edges connecting parent -> child */}
          {layout.positioned.map((pos) => {
            if (!pos.node.parent_id) return null;
            const parent = layout.byId.get(pos.node.parent_id);
            if (!parent) return null;
            const color = branchStroke(pos.node);
            const isCutoff = pos.node.branch_type === "cutoff_trap";
            const midX = (parent.x + pos.x) / 2;
            const d = `M ${parent.x} ${parent.y} C ${midX} ${parent.y}, ${midX} ${pos.y}, ${pos.x} ${pos.y}`;
            return (
              <path
                key={`edge-${pos.node.node_id}`}
                d={d}
                fill="none"
                stroke={color}
                strokeWidth={pos.node.branch_type === "golden_path" ? 3 : 2}
                strokeDasharray={isCutoff ? "6 4" : undefined}
                opacity={isCutoff ? 0.8 : 0.95}
              />
            );
          })}

          {/* Nodes with uncertainty halo for Blind Spots */}
          {layout.positioned.map((pos) => {
            const { node, x, y } = pos;
            const isSelected = node.node_id === selectedNodeId;
            const color = branchStroke(node);
            const haloRadius = 15 + Math.min(20, node.sigma * 80);

            return (
              <g
                key={node.node_id}
                transform={`translate(${x}, ${y})`}
                onClick={() => onSelectNode(node)}
                style={{ cursor: "pointer" }}
                data-testid={`tree-node-${node.node_id}`}
              >
                {node.branch_type === "blind_spot" && (
                  <circle r={haloRadius} fill="rgba(100, 116, 139, 0.22)" stroke="#64748b" strokeDasharray="3 3" />
                )}
                <circle
                  r={isSelected ? 14 : 11}
                  fill="#161b22"
                  stroke={isSelected ? COLORS.goldenStroke : color}
                  strokeWidth={isSelected ? 3.5 : 2.5}
                />
                <text
                  y={4}
                  textAnchor="middle"
                  fill="#e6edf3"
                  fontSize="9.5"
                  fontFamily="var(--mono)"
                >
                  {Math.round(node.p_pass * 100)}
                </text>
                <text
                  y={25}
                  textAnchor="middle"
                  fill="#8b949e"
                  fontSize="9.5"
                  fontFamily="var(--mono)"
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

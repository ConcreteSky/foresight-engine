import React from "react";
import type { TreeNode } from "../api/client";

interface NodeInspectorProps {
  node: TreeNode | null;
}

export const NodeInspector: React.FC<NodeInspectorProps> = ({ node }) => {
  if (!node) {
    return (
      <aside className="panel">
        <h3 className="panel-title">Node Inspector</h3>
        <p style={{ color: "var(--pencil-mid)", fontSize: "0.85rem", margin: 0 }}>
          Select any step node on the branching tree to inspect its survival score, regression
          risk, AST blast radius, uncertainty band, and ground-truth outcome.
        </p>
      </aside>
    );
  }

  return (
    <aside className="panel" aria-label="Selected step node inspector">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
        <h3 className="panel-title" style={{ margin: 0 }}>
          Step {node.step_idx + 1} Diagnostics
        </h3>
        <span className={`tag ${node.gate_action === "VETO" ? "veto" : "commit"}`}>
          {node.gate_action}
        </span>
      </div>

      <p className="mono" style={{ fontSize: "0.74rem", color: "var(--pencil-mid)", margin: "6px 0 8px" }}>
        {node.rollout_id}
      </p>
      <p style={{ fontSize: "0.84rem", margin: 0, color: "var(--pencil-bright)" }}>
        {node.action_summary}
      </p>

      <div className="metric-grid-2x2">
        <div className="metric-cell">
          <div className="metric-cell-label">Test Survival</div>
          <div className="metric-cell-val">{(node.p_pass * 100).toFixed(1)}%</div>
        </div>
        <div className="metric-cell">
          <div className="metric-cell-label">Regression Risk</div>
          <div
            className="metric-cell-val"
            style={{ color: node.p_reg > 0.35 ? "var(--veto-red)" : "var(--ink-white)" }}
          >
            {(node.p_reg * 100).toFixed(1)}%
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-cell-label">AST Blast Radius</div>
          <div className="metric-cell-val">{node.call_graph_fan_in} callers</div>
        </div>
        <div className="metric-cell">
          <div className="metric-cell-label">Ground Truth</div>
          <div
            className="metric-cell-val"
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              color: node.ground_truth_resolved ? "var(--ink-white)" : "var(--veto-red)",
            }}
          >
            {node.ground_truth_resolved && <span className="fremen-dot" />}
            {node.ground_truth_resolved ? "RESOLVED" : "FAILED"}
          </div>
        </div>
      </div>

      {node.diff_excerpt && (
        <pre
          className="code-editor"
          style={{ marginTop: 12, maxHeight: 150, overflow: "auto", fontSize: "0.72rem" }}
        >
          {node.diff_excerpt}
        </pre>
      )}
    </aside>
  );
};

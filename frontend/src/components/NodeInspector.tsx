import React from "react";
import type { TreeNode } from "../api/client";

interface NodeInspectorProps {
  node: TreeNode | null;
}

export const NodeInspector: React.FC<NodeInspectorProps> = ({ node }) => {
  if (!node) {
    return (
      <aside className="card">
        <h3 style={{ marginTop: 0 }}>Node Inspector</h3>
        <p style={{ color: "var(--muted)", fontSize: "0.875rem" }}>
          Click any step node in the Foresight Horizon tree to inspect its pre-commit survival
          probability, regression risk, AST call-graph blast radius, uncertainty band, and actual
          ground-truth Docker test outcome.
        </p>
      </aside>
    );
  }

  return (
    <aside className="card" aria-label="Selected step node inspector">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
        <h3 style={{ margin: 0, fontSize: "1rem" }}>Step {node.step_idx + 1} Diagnostics</h3>
        <span
          className={`badge ${
            node.branch_type === "golden_path"
              ? "golden"
              : node.branch_type === "cutoff_trap"
                ? "cutoff"
                : "blind"
          }`}
        >
          {node.gate_action}
        </span>
      </div>

      <p className="mono" style={{ fontSize: "0.78rem", color: "var(--muted)", marginTop: 6 }}>
        {node.rollout_id}
      </p>
      <p style={{ fontSize: "0.875rem", margin: "8px 0 0" }}>{node.action_summary}</p>

      <div className="metric-grid">
        <div className="metric-box">
          <div className="metric-label">Hidden-Test Survival</div>
          <div className="metric-val mono" style={{ color: "var(--emerald)" }}>
            {(node.p_pass * 100).toFixed(1)}%
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Regression Risk</div>
          <div className="metric-val mono" style={{ color: "var(--red)" }}>
            {(node.p_reg * 100).toFixed(1)}%
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Call-Graph Blast Radius</div>
          <div className="metric-val mono">{node.call_graph_fan_in} callers</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Uncertainty Band (σ)</div>
          <div className="metric-val mono">±{node.sigma.toFixed(3)}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Source vs. Test Diff</div>
          <div className="metric-val mono">
            {node.source_diff_lines} src / {node.test_diff_lines} test
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Ground-Truth Outcome</div>
          <div
            className="metric-val mono"
            style={{ color: node.ground_truth_resolved ? "var(--emerald)" : "var(--red)" }}
          >
            {node.ground_truth_resolved ? "RESOLVED" : "UNRESOLVED"}
          </div>
        </div>
      </div>

      {node.diff_excerpt && (
        <div>
          <div className="metric-label" style={{ marginTop: 12 }}>
            Diff Excerpt
          </div>
          <pre className="diff-box mono">{node.diff_excerpt}</pre>
        </div>
      )}
    </aside>
  );
};

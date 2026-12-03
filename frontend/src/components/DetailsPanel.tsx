import React from "react";
import type { BranchTreeNode } from "../api/client";

interface DetailsPanelProps {
  node: BranchTreeNode | null;
  deltaVeto: number;
  sigmaFork: number;
  tokenBudget: number;
}

export const DetailsPanel: React.FC<DetailsPanelProps> = ({
  node,
  deltaVeto,
  sigmaFork,
  tokenBudget,
}) => {
  if (!node) return null;

  return (
    <details className="details-panel" data-testid="details-panel">
      <summary className="details-summary">Details</summary>
      <div className="details-grid">
        <div
          className="metric-cell"
          title="Estimated probability that this change passes tests without failing existing checks."
        >
          <div className="metric-cell-label details-metric-label">
            Test pass chance (p_pass)
          </div>
          <div className="metric-cell-val">{(node.p_pass * 100).toFixed(1)}%</div>
        </div>

        <div
          className="metric-cell"
          title="Estimated probability that this change introduces a regression or breaks callers."
        >
          <div className="metric-cell-label details-metric-label">
            Regression risk (p_reg)
          </div>
          <div className="metric-cell-val">{(node.p_reg * 100).toFixed(1)}%</div>
        </div>

        <div
          className="metric-cell"
          title="Ensemble disagreement across the 5 scoring models."
        >
          <div className="metric-cell-label details-metric-label">
            Model uncertainty (σ)
          </div>
          <div className="metric-cell-val">{node.sigma.toFixed(4)}</div>
        </div>

        <div
          className="metric-cell"
          title="Overall state value V(s) combining pass chance, regression risk, and edit hygiene."
        >
          <div className="metric-cell-label details-metric-label">
            State score V(s)
          </div>
          <div className="metric-cell-val">{node.value_pre.toFixed(4)}</div>
        </div>

        <div
          className="metric-cell"
          title="Maximum allowed value drop before Foresight blocks an edit with VETO."
        >
          <div className="metric-cell-label details-metric-label">
            Veto threshold (δ_veto)
          </div>
          <div className="metric-cell-val">{deltaVeto.toFixed(4)}</div>
        </div>

        <div
          className="metric-cell"
          title="Maximum allowed model disagreement before Foresight flags FORK for review."
        >
          <div className="metric-cell-label details-metric-label">
            Fork threshold (σ_fork)
          </div>
          <div className="metric-cell-val">{sigmaFork.toFixed(4)}</div>
        </div>

        <div
          className="metric-cell"
          title="Token budget used by the gating controller."
        >
          <div className="metric-cell-label details-metric-label">
            Token budget
          </div>
          <div className="metric-cell-val">{tokenBudget.toLocaleString()}</div>
        </div>
      </div>
    </details>
  );
};

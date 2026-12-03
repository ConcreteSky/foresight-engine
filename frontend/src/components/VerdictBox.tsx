import React from "react";
import type { BranchForesightResponsePayload, BranchTreeNode } from "../api/client";

const FALLBACK_REASON =
  "No specific risk signal; the decision comes from the overall model score.";

interface VerdictBoxProps {
  result: BranchForesightResponsePayload;
}

const DECISION_META: Record<
  "COMMIT" | "VETO" | "FORK",
  { badgeClass: string; bannerClass: string; headline: string }
> = {
  COMMIT: {
    badgeClass: "commit",
    bannerClass: "commit",
    headline: "Safe to proceed",
  },
  VETO: {
    badgeClass: "veto",
    bannerClass: "veto",
    headline: "Blocked — risky change detected",
  },
  FORK: {
    badgeClass: "",
    bannerClass: "fork",
    headline: "Uncertain — review or compare alternatives",
  },
};

export function resolvePrimaryNode(
  result: BranchForesightResponsePayload
): BranchTreeNode | null {
  return (
    (result.verdict?.node_id
      ? result.tree_nodes.find((n) => n.node_id === result.verdict?.node_id)
      : undefined) ??
    result.branches?.[0] ??
    result.tree_nodes.find((n) => n.branch_id === "branch_1") ??
    result.tree_nodes.find((n) => n.node_id === result.summary.recommended_node_id) ??
    result.tree_nodes.find((n) => n.branch_id !== "root") ??
    result.tree_nodes[0] ??
    null
  );
}

export const VerdictBox: React.FC<VerdictBoxProps> = ({ result }) => {
  const primaryNode = resolvePrimaryNode(result);
  const rawDecision = (
    result.verdict?.decision ??
    primaryNode?.gate_action ??
    result.summary.branch1_decision ??
    "COMMIT"
  ).toUpperCase();

  const decision: "COMMIT" | "VETO" | "FORK" =
    rawDecision === "VETO" || rawDecision === "FORK" || rawDecision === "COMMIT"
      ? rawDecision
      : "COMMIT";

  const rawExplanation =
    result.verdict?.explanation && result.verdict.explanation.length > 0
      ? result.verdict.explanation
      : primaryNode?.explanation && primaryNode.explanation.length > 0
        ? primaryNode.explanation
        : [];

  const reasons =
    rawExplanation.length > 0 ? rawExplanation.slice(0, 3) : [FALLBACK_REASON];

  const meta = DECISION_META[decision];
  const branchLabel = result.verdict?.branch_label ?? primaryNode?.branch_label;

  return (
    <section
      className={`verdict-banner verdict-box ${meta.bannerClass}`}
      data-testid="verdict-box"
      aria-label="Foresight Verdict"
    >
      <div className="verdict-head" style={{ flexWrap: "wrap", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span
            className={`tag verdict-decision-pill ${meta.badgeClass}`}
            data-testid="verdict-decision"
          >
            {decision}
          </span>
          <strong style={{ color: "var(--ink-white)", fontSize: "1.15rem" }}>
            {meta.headline}
          </strong>
        </div>
        {branchLabel && (
          <span className="mono" style={{ fontSize: "0.875rem", color: "var(--pencil-light)" }}>
            {branchLabel}
          </span>
        )}
      </div>

      <ul className="verdict-reasons" data-testid="verdict-explanations">
        {reasons.map((sentence, idx) => (
          <li key={idx}>{sentence}</li>
        ))}
      </ul>
    </section>
  );
};

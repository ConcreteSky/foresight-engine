import React, { useState } from "react";
import type { ReplayEntry, TrajectoryTree, TreeNode } from "../api/client";
import { ForesightHorizon } from "./ForesightHorizon";

const FALLBACK_REASON =
  "No specific risk signal; the decision comes from the overall model score.";

type TrajectoryNodeWithExplanation = TreeNode & {
  explanation?: string[] | string | null;
};

export interface ReplayComparisonProps {
  replays: ReplayEntry[];
  trajectories: TrajectoryTree[];
  loading?: boolean;
  error?: string | null;
}

function formatExplanation(explanation?: string[] | string | null): string {
  if (Array.isArray(explanation)) {
    const sentences = explanation
      .map((item) => String(item).trim())
      .filter(Boolean)
      .slice(0, 2);
    return sentences.length > 0 ? sentences.join(" ") : FALLBACK_REASON;
  }
  if (typeof explanation === "string") {
    const trimmed = explanation.trim();
    return trimmed.length > 0 ? trimmed : FALLBACK_REASON;
  }
  return FALLBACK_REASON;
}

function getDecisionBadgeProps(decision: string): {
  className: string;
  style?: React.CSSProperties;
} {
  if (decision === "VETO") {
    return { className: "tag veto" };
  }
  if (decision === "FORK") {
    return {
      className: "tag",
      style: { borderColor: "var(--fremen-blue)", color: "var(--ink-white)" },
    };
  }
  if (decision === "BACKTRACK") {
    return {
      className: "tag",
      style: { borderStyle: "dashed", borderColor: "var(--pencil-light)", color: "var(--ink-white)" },
    };
  }
  return { className: "tag" };
}

function renderArmCard(
  title: string,
  tokens: number,
  stepsCount: number,
  outcomeLabel: string
) {
  return (
    <section className="panel">
      <h3 className="panel-title">{title}</h3>
      <dl
        style={{
          margin: 0,
          display: "grid",
          gap: 12,
        }}
      >
        <div>
          <dt className="field-label" style={{ marginBottom: 2 }}>
            Tokens
          </dt>
          <dd
            className="mono"
            style={{
              margin: 0,
              fontSize: "1.45rem",
              fontWeight: 600,
              color: "var(--ink-white)",
            }}
          >
            {tokens.toLocaleString()}
          </dd>
        </div>

        <div>
          <dt className="field-label" style={{ marginBottom: 2 }}>
            Steps
          </dt>
          <dd
            className="mono"
            style={{
              margin: 0,
              fontSize: "1.1rem",
              color: "var(--pencil-bright)",
            }}
          >
            {stepsCount}
          </dd>
        </div>

        <div>
          <dt className="field-label" style={{ marginBottom: 2 }}>
            Outcome
          </dt>
          <dd
            style={{
              margin: 0,
              fontSize: "0.92rem",
              color: "var(--pencil-light)",
            }}
          >
            {outcomeLabel}
          </dd>
        </div>
      </dl>
    </section>
  );
}

export const ReplayComparison: React.FC<ReplayComparisonProps> = ({
  replays,
  trajectories,
  loading = false,
  error = null,
}) => {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (loading) {
    return (
      <div className="panel">
        <p style={{ color: "var(--pencil-mid)", margin: 0 }}>Loading recorded runs...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="panel">
        <p className="error-banner" style={{ margin: 0 }}>
          {error}
        </p>
      </div>
    );
  }

  if (!replays.length) {
    return (
      <div className="panel">
        <p style={{ color: "var(--pencil-mid)", margin: 0 }}>No recorded runs available.</p>
      </div>
    );
  }

  const safeIdx = Math.min(selectedIdx, replays.length - 1);
  const activeReplay = replays[safeIdx];
  const matchingTrajectory = (trajectories ?? []).find(
    (t) => t.instance_id === activeReplay.instance_id
  );

  const attemptsCount = matchingTrajectory ? matchingTrajectory.num_rollouts : 0;
  const resolvedRolloutCount = matchingTrajectory
    ? new Set(
        matchingTrajectory.nodes
          .filter((node) => node.ground_truth_resolved === true)
          .map((node) => node.rollout_id)
      ).size
    : 0;

  const outcomeLabel =
    matchingTrajectory && resolvedRolloutCount === 0
      ? `Not resolved (0 of ${attemptsCount} attempts resolved)`
      : "Not exported per arm";

  const nonCommitSteps: TrajectoryNodeWithExplanation[] = matchingTrajectory
    ? (matchingTrajectory.nodes as TrajectoryNodeWithExplanation[]).filter(
        (node) => node.gate_action.toUpperCase() !== "COMMIT"
      )
    : [];

  return (
    <div>
      {/* (a) Case picker */}
      <div
        className="controls-bar"
        style={{
          flexDirection: "column",
          alignItems: "flex-start",
          gap: 8,
        }}
      >
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 12,
            width: "100%",
          }}
        >
          <label
            htmlFor="replay-select"
            className="field-label"
            style={{ margin: 0, whiteSpace: "nowrap" }}
          >
            Recorded run, not a live agent
          </label>
          <select
            id="replay-select"
            value={safeIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            style={{ width: "auto", minWidth: "min(280px, 100%)", maxWidth: "100%" }}
          >
            {replays.map((entry, idx) => (
              <option key={entry.instance_id} value={idx}>
                {entry.instance_id} ({entry.repo})
              </option>
            ))}
          </select>
        </div>

        <p
          className="mono"
          style={{
            margin: 0,
            fontSize: "0.88rem",
            color: "var(--pencil-light)",
          }}
        >
          {activeReplay.instance_id} · {activeReplay.repo} · attempts: {attemptsCount} · resolved:{" "}
          {resolvedRolloutCount}
        </p>
      </div>

      {/* (b) Branching tree visualization */}
      {matchingTrajectory && <ForesightHorizon trajectory={matchingTrajectory} />}

      {/* (c) Two side-by-side cards */}
      <div className="replay-cards-grid">
        {renderArmCard(
          "Without Foresight",
          activeReplay.unsteered_tokens,
          activeReplay.unsteered_steps.length,
          outcomeLabel
        )}
        {renderArmCard(
          "With Foresight",
          activeReplay.steered_tokens,
          activeReplay.steered_steps.length,
          outcomeLabel
        )}
      </div>

      <p
        style={{
          margin: "10px 0 0",
          fontSize: "0.875rem",
          color: "var(--pencil-light)",
        }}
      >
        Steps count executed steps in the replayed trajectory; in the benchmark replay, forked
        branches are charged to tokens but excluded from step counts.
      </p>

      {/* (c) What Foresight did */}
      <section className="panel" style={{ marginTop: 20 }}>
        <h3 className="panel-title">What Foresight did</h3>
        {nonCommitSteps.length === 0 ? (
          <p style={{ margin: 0, color: "var(--pencil-light)", fontSize: "0.92rem" }}>
            Foresight committed every step in this run.
          </p>
        ) : (
          <ul className="what-foresight-did-list">
            {nonCommitSteps.map((node) => {
              const decision = node.gate_action.toUpperCase();
              const badgeProps = getDecisionBadgeProps(decision);
              const borderColor =
                decision === "VETO"
                  ? "var(--veto-red)"
                  : decision === "FORK"
                    ? "var(--fremen-blue)"
                    : "var(--pencil-line)";
              const diffExcerpt = typeof node.diff_excerpt === "string" ? node.diff_excerpt : "";

              return (
                <li
                  key={node.node_id}
                  style={{ borderLeft: `3px solid ${borderColor}` }}
                >
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 10,
                      flexWrap: "wrap",
                    }}
                  >
                    <strong className="mono" style={{ fontSize: "0.92rem", color: "var(--ink-white)" }}>
                      Step {node.step_idx}
                    </strong>
                    <span {...badgeProps}>{decision}</span>
                  </div>

                  <p
                    style={{
                      margin: "6px 0 0",
                      fontSize: "0.92rem",
                      color: "var(--ink-body)",
                      lineHeight: 1.55,
                    }}
                  >
                    {formatExplanation(node.explanation)}
                  </p>

                  {diffExcerpt.trim().length > 0 && (
                    <details style={{ marginTop: 8 }}>
                      <summary
                        className="details-summary"
                        style={{ padding: "4px 0", fontSize: "0.875rem" }}
                      >
                        Show diff
                      </summary>
                      <pre
                        className="mono"
                        style={{
                          margin: "6px 0 0",
                          padding: 10,
                          background: "var(--bg-input)",
                          border: "1px solid var(--pencil-faint)",
                          borderRadius: 2,
                          fontSize: "0.85rem",
                          color: "var(--pencil-bright)",
                          overflowX: "auto",
                          whiteSpace: "pre-wrap",
                          wordBreak: "break-word",
                        }}
                      >
                        {diffExcerpt}
                      </pre>
                    </details>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {/* (d) Bottom caption */}
      <p
        style={{
          margin: "16px 0 0",
          fontSize: "0.875rem",
          color: "var(--pencil-mid)",
        }}
      >
        Offline replay of recorded runs. It does not show how a live agent would behave after a
        veto or backtrack.
      </p>
    </div>
  );
};

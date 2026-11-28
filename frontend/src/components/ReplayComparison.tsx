import React, { useState } from "react";
import type { ReplayEntry } from "../api/client";

interface ReplayComparisonProps {
  replays: ReplayEntry[];
}

export const ReplayComparison: React.FC<ReplayComparisonProps> = ({ replays }) => {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (!replays.length) {
    return (
      <div className="panel">
        <p style={{ color: "var(--pencil-mid)", margin: 0 }}>No exported replay timelines found.</p>
      </div>
    );
  }

  const current = replays[Math.min(selectedIdx, replays.length - 1)];

  return (
    <div>
      <div className="controls-bar" style={{ borderBottom: "none", paddingBottom: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <label htmlFor="replay-select" className="field-label" style={{ margin: 0 }}>
            Replay Issue
          </label>
          <select
            id="replay-select"
            value={selectedIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            style={{ width: "auto", minWidth: 260 }}
          >
            {replays.map((r, i) => (
              <option key={r.instance_id} value={i}>
                {r.instance_id} ({r.repo})
              </option>
            ))}
          </select>
        </div>

        <span className="tag commit">
          Steps saved: {current.steps_saved} · Tokens saved: {current.tokens_saved.toLocaleString()}
        </span>
      </div>

      <div className="replay-columns">
        <section className="panel">
          <h4 className="panel-title">
            Unsteered Agent{" "}
            <span className="mono" style={{ fontSize: "0.78rem", color: "var(--pencil-mid)" }}>
              ({current.unsteered_tokens.toLocaleString()} tok)
            </span>
          </h4>
          {current.unsteered_steps.slice(0, 12).map((s) => (
            <div key={`un-${s.step_idx}`} className={`step-row ${s.event}`}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.76rem" }}>
                <strong className="mono">Step {s.step_idx + 1}</strong>
                <span className="mono" style={{ color: "var(--pencil-mid)" }}>
                  p_pass {(s.p_pass * 100).toFixed(0)}% · fan-in {s.blast_radius}
                </span>
              </div>
              <div style={{ fontSize: "0.82rem", color: "var(--pencil-light)", marginTop: 3 }}>
                {s.action}
              </div>
            </div>
          ))}
        </section>

        <section className="panel">
          <h4 className="panel-title">
            Foresight-Steered Agent{" "}
            <span className="mono" style={{ fontSize: "0.78rem", color: "var(--ink-white)" }}>
              ({current.steered_tokens.toLocaleString()} tok)
            </span>
          </h4>
          {current.steered_steps.slice(0, 12).map((s) => (
            <div key={`st-${s.step_idx}`} className={`step-row ${s.event}`}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.76rem" }}>
                <strong className="mono">
                  Step {s.step_idx + 1} · {s.event.toUpperCase()}
                </strong>
                <span className="mono" style={{ color: "var(--pencil-mid)" }}>
                  p_pass {(s.p_pass * 100).toFixed(0)}% · fan-in {s.blast_radius}
                </span>
              </div>
              <div style={{ fontSize: "0.82rem", color: "var(--pencil-bright)", marginTop: 3 }}>
                {s.action}
              </div>
            </div>
          ))}
        </section>
      </div>
    </div>
  );
};

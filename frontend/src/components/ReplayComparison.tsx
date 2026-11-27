import React, { useState } from "react";
import type { ReplayEntry } from "../api/client";

interface ReplayComparisonProps {
  replays: ReplayEntry[];
}

export const ReplayComparison: React.FC<ReplayComparisonProps> = ({ replays }) => {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (!replays.length) {
    return (
      <div className="card">
        <p style={{ color: "var(--muted)" }}>
          No exported replay timelines yet. Run <code>scripts/export_web_artifacts.py</code>.
        </p>
      </div>
    );
  }

  const current = replays[Math.min(selectedIdx, replays.length - 1)];

  return (
    <div>
      <div className="controls-row">
        <label htmlFor="replay-select" style={{ fontSize: "0.875rem", color: "var(--muted)" }}>
          Held-out Issue:
        </label>
        <select
          id="replay-select"
          value={selectedIdx}
          onChange={(e) => setSelectedIdx(Number(e.target.value))}
        >
          {replays.map((r, i) => (
            <option key={r.instance_id} value={i}>
              {r.instance_id} ({r.repo})
            </option>
          ))}
        </select>

        <span className="badge golden mono">
          Steps saved: {current.steps_saved} · Tokens saved: {current.tokens_saved.toLocaleString()}
        </span>
      </div>

      <div className="replay-grid">
        <section className="card">
          <h3 style={{ marginTop: 0 }}>
            Unsteered Agent{" "}
            <span className="mono" style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
              ({current.unsteered_tokens.toLocaleString()} tokens)
            </span>
          </h3>
          {current.unsteered_steps.map((s) => (
            <div key={`un-${s.step_idx}`} className={`step-item ${s.event}`}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.8rem" }}>
                <strong className="mono">Step {s.step_idx + 1}</strong>
                <span className="mono" style={{ color: "var(--muted)" }}>
                  p_pass {(s.p_pass * 100).toFixed(0)}% · fan-in {s.blast_radius}
                </span>
              </div>
              <div style={{ fontSize: "0.85rem", marginTop: 4 }}>{s.action}</div>
            </div>
          ))}
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>
            Foresight-Steered Agent{" "}
            <span className="mono" style={{ fontSize: "0.82rem", color: "var(--emerald)" }}>
              ({current.steered_tokens.toLocaleString()} tokens)
            </span>
          </h3>
          {current.steered_steps.map((s) => (
            <div key={`st-${s.step_idx}`} className={`step-item ${s.event}`}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.8rem" }}>
                <strong className="mono">
                  Step {s.step_idx + 1} ({s.event.toUpperCase()})
                </strong>
                <span className="mono" style={{ color: "var(--muted)" }}>
                  p_pass {(s.p_pass * 100).toFixed(0)}% · fan-in {s.blast_radius}
                </span>
              </div>
              <div style={{ fontSize: "0.85rem", marginTop: 4 }}>{s.action}</div>
            </div>
          ))}
        </section>
      </div>
    </div>
  );
};

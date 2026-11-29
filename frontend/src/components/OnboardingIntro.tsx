import React from "react";
import { SandwormBackdrop, SandwormMawMark } from "./ShaiHuludArt";

interface OnboardingIntroProps {
  onContinue: () => void;
  datasetStats?: {
    num_trajectories: number;
    num_repos: number;
    num_issues: number;
  } | null;
}

export const OnboardingIntro: React.FC<OnboardingIntroProps> = ({ onContinue, datasetStats }) => {
  const trajLabel = datasetStats
    ? `${datasetStats.num_trajectories.toLocaleString()} SWE-agent trajectories across ${datasetStats.num_repos.toLocaleString()} repos`
    : "real multi-rollout SWE-agent trajectories across hundreds of Python repos";
  return (
    <div className="intro-screen">
      <SandwormBackdrop variant="intro" />
      <main className="intro-content">
        <SandwormMawMark size={156} />
        <h1 className="intro-title">Foresight Engine</h1>
        <p className="intro-subtitle">
          Evaluates coding-agent edits before execution—cutting off bloated or breaking patches
          before tests even run.
        </p>

        <div className="intro-grid">
          <div className="intro-block">
            <div className="intro-block-head mono">
              <span className="fremen-dot" />
              <span>01 · INSPECT</span>
            </div>
            <p>
              Parses proposed Python edits live to measure AST call-graph blast radius and diff
              hygiene.
            </p>
          </div>

          <div className="intro-block">
            <div className="intro-block-head mono">
              <span className="fremen-dot" />
              <span>02 · PREDICT</span>
            </div>
            <p>
              Runs a real 5-model Process Reward Model trained on {trajLabel}.
            </p>
          </div>

          <div className="intro-block">
            <div className="intro-block-head mono">
              <span className="fremen-dot" />
              <span>03 · STEER</span>
            </div>
            <p>
              Commits clean surgical fixes, vetoes breaking edits, backtracks dead ends, and forks
              worktrees only on blind spots.
            </p>
          </div>
        </div>

        <button type="button" className="btn-primary" onClick={onContinue}>
          Continue to Engine →
        </button>
      </main>
    </div>
  );
};

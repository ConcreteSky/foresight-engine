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
  const numTrajs = datasetStats?.num_trajectories ?? 8570;
  const numRepos = datasetStats?.num_repos ?? 725;
  const trajLabel = `${numTrajs.toLocaleString()} SWE-agent trajectories across ${numRepos.toLocaleString()} repos`;
  return (
    <div className="intro-screen">
      <SandwormBackdrop variant="intro" />
      <main className="intro-content">
        <SandwormMawMark size={156} />
        <h1 className="intro-title">Foresight Engine</h1>
        <p className="intro-subtitle">
          An empirical study and interactive benchmark of pre-commit Process Reward Models and
          budget-aware tree search for Python coding agents.
        </p>

        <div className="intro-grid">
          <div className="intro-block">
            <div className="intro-block-head mono">
              <span className="fremen-dot" />
              <span>01 · INSPECT</span>
            </div>
            <p>
              Parses proposed Python diffs with an import-qualified AST call-graph and static checks
              before running tests.
            </p>
          </div>

          <div className="intro-block">
            <div className="intro-block-head mono">
              <span className="fremen-dot" />
              <span>02 · EVALUATE</span>
            </div>
            <p>
              Scores edits with a 5-model Process Reward Model calibrated across {trajLabel} under
              10-fold repo-disjoint LORO.
            </p>
          </div>

          <div className="intro-block">
            <div className="intro-block-head mono">
              <span className="fremen-dot" />
              <span>03 · BENCHMARK</span>
            </div>
            <p>
              Compares pre-commit vetoing, worktree forking, and backtracking under an equal token
              cap, with full ablations and error analysis.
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

"""Drop-in live agent steering wrapper (`ForesightAgentWrapper`).

Integrates directly into OpenAI-compatible, SWE-agent, or OpenHands tool-call loops:
1. Intercepts a proposed edit (`ProposedEdit`) before applying it permanently.
2. Incrementally updates the cached `ASTCallGraph`, computes real `issue_symbol_cosine`,
   runs `ruff` on updated Python files, and scores with Pre-Commit `M_pre`.
3. Enforces the 3-way Pre-Commit gate (`COMMIT`, `VETO` with feedback, or `FORK` 2 isolated
   git worktrees — returning `FORK_REQUIRED` if no alternative candidate is supplied).
4. On execution, computes real `traceback_repeat_sim`, scores with Post-Execution `M_post`,
   and runs additive `V_retry` backtracking, restoring the git working tree, truncating
   agent message history, and injecting `[Foresight Backtrack Summary]`.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from foresight.ast_graph import ASTCallGraph
from foresight.config import BacktrackConfig, GatingConfig, ModelConfig
from foresight.features import (
    MAX_STEP_BUDGET,
    MAX_TOKEN_BUDGET,
    compute_issue_symbol_cosine,
    compute_thrash_ratio,
    compute_traceback_repeat_sim,
    run_ruff_error_count,
    split_source_and_test_diff,
)
from foresight.model import ForesightPrediction
from foresight.tree_search import ForesightTreeController, SearchNode, compute_progress_score
from foresight.worktree import ContextRollbackState, WorktreeManager


class PRMScorer(Protocol):
    """Minimal scoring protocol implemented by TabularPRMEnsemble, NeuralPRMEnsemble, or custom scorers."""

    def predict_one(self, record: dict[str, Any]) -> ForesightPrediction: ...


@dataclass(frozen=True)
class ProposedEdit:
    """A single proposed edit intercepted from an AI coding agent tool call."""

    step_idx: int
    action_summary: str
    unified_diff: str
    file_updates: Mapping[str, str | None]
    tokens_spent: float = 1400.0


@dataclass(frozen=True)
class ExecutionOutcome:
    """Observed test/command execution result inside the repo or an isolated worktree."""

    exit_code: int
    tests_passed: int
    tests_failed: int
    stderr: str = ""
    stdout: str = ""


@dataclass(frozen=True)
class AgentStepResult:
    """Structured result returned to the outer coding agent loop."""

    decision: str  # COMMIT | VETO | FORK_REQUIRED | FORK_SELECTED | BACKTRACKED
    applied: bool
    backtracked_to_step: int | None
    feedback_message: str | None
    v_pre: float
    v_post: float | None
    sigma: float
    blast_radius: int
    execution: ExecutionOutcome | None


class _StaticFallbackScorer:
    """Reference-free static scorer used when no trained checkpoint is supplied."""

    def __init__(self, mode: str = "pre", cfg: ModelConfig | None = None) -> None:
        self.mode = mode
        self.cfg = cfg or ModelConfig()

    def predict_one(self, record: dict[str, Any]) -> ForesightPrediction:
        syntax_pen = 0.55 if int(record.get("ast_parse_ok", 1)) == 0 else 0.0
        bloat_pen = min(0.35, float(record.get("source_diff_lines", 0)) / 300.0)
        fan_pen = min(0.25, float(record.get("call_graph_fan_in", 0)) / 25.0)
        p_pass = max(0.05, min(0.95, 0.78 - syntax_pen - bloat_pen - 0.5 * fan_pen))
        p_reg = max(0.05, min(0.95, 0.10 + syntax_pen + fan_pen))
        q_hyg = max(0.05, min(1.0, 0.92 - syntax_pen - bloat_pen))

        if self.mode == "post":
            if int(record.get("post_exit_code", 0)) != 0 or int(record.get("delta_tests_failed", 0)) > 0:
                p_pass = max(0.02, p_pass - 0.55)
                p_reg = min(0.98, p_reg + 0.55)
            elif int(record.get("delta_tests_passed", 0)) > 0:
                p_pass = min(0.98, p_pass + 0.15)
                p_reg = max(0.02, p_reg - 0.05)

        val = p_pass - self.cfg.w_reg * p_reg + self.cfg.w_q * q_hyg
        sigma = 0.04 + 0.02 * min(4, int(record.get("call_graph_fan_in", 0)))
        return ForesightPrediction(
            p_pass=round(p_pass, 4),
            p_reg=round(p_reg, 4),
            q_hygiene=round(q_hyg, 4),
            c_rem=2400.0,
            value=round(val, 4),
            sigma=round(sigma, 4),
            delta_tests_next=0.0,
            delta_thrash_next=0.0,
            member_values=(round(val, 4),),
        )


class ForesightAgentWrapper:
    """Drop-in steering middleware wrapping an AI coding agent's edit-test loop."""

    def __init__(
        self,
        repo_dir: Path,
        *,
        issue_text: str = "",
        pre_model: PRMScorer | None = None,
        post_model: PRMScorer | None = None,
        gating_cfg: GatingConfig | None = None,
        backtrack_cfg: BacktrackConfig | None = None,
        token_budget: float = 40000.0,
        worktree_root: Path | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.issue_text = issue_text
        self.pre_model: PRMScorer = pre_model or _StaticFallbackScorer(mode="pre")
        self.post_model: PRMScorer = post_model or _StaticFallbackScorer(mode="post")
        self.controller = ForesightTreeController(
            gating_cfg=gating_cfg or GatingConfig(),
            backtrack_cfg=backtrack_cfg or BacktrackConfig(),
            token_budget=token_budget,
        )
        self.context = ContextRollbackState()
        self.ast_graph = ASTCallGraph.from_directory(self.repo_dir)
        self.worktree_root = worktree_root or (self.repo_dir.parent / ".foresight_worktrees")
        self.worktree_mgr = WorktreeManager(self.repo_dir, self.worktree_root)

        self._history_files: list[set[str]] = []
        self._prev_exit_code = 0
        self._prev_pass_rate = 0.0
        self._prev_tests_ran = 0
        self._prev_passed = 0
        self._prev_failed = 0
        self._prev_stderr = ""
        self._best_pass_rate = 0.0
        self._step_commits: dict[int, str] = {}
        self.last_pre_features: dict[str, Any] = {}
        self.last_post_features: dict[str, Any] = {}

        # Snapshot initial repository state via non-polluting git write-tree (never mutates branch history!)
        self._step_trees: dict[int, str] = {}
        init_tree = self._snapshot_tree()
        self._step_trees[0] = init_tree
        s0 = SearchNode(
            node_id="s0",
            step_idx=0,
            parent_id=None,
            v_post=0.65,
            v_pre=0.65,
            p_pass=0.65,
            p_reg=0.10,
            q_hygiene=0.90,
            c_rem=2400.0,
            sigma=0.03,
            prog_score=0.0,
            commit_ref=init_tree,
            action_summary="Initial clean checkpoint",
        )
        self.controller.add_node(s0)
        self.context.record_step_message(0, "system", "Initialized Foresight checkpoint s0.")

    def _snapshot_tree(self) -> str:
        """Capture working-tree snapshot into a git tree SHA using a temporary index (zero commits on HEAD)."""
        import os

        with tempfile.TemporaryDirectory(prefix="foresight_idx_") as tmp_dir:
            tmp_idx = str(Path(tmp_dir) / "index")
            env = {**os.environ, "GIT_INDEX_FILE": tmp_idx}
            subprocess.run(
                ["git", "add", "-A"],
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            proc = subprocess.run(
                ["git", "write-tree"],
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.strip()

    def _restore_git_checkpoint(self, tree_sha: str) -> None:
        """Restore working directory to a previously snapshotted tree SHA without touching git branch history."""
        subprocess.run(
            ["git", "read-tree", "--reset", "-u", tree_sha],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess.run(
            ["git", "clean", "-fd"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        self.ast_graph = ASTCallGraph.from_directory(self.repo_dir)

    def _apply_updates_to_dir(self, target_dir: Path, updates: Mapping[str, str | None]) -> None:
        for rel, content in updates.items():
            fpath = target_dir / rel
            if content is None:
                if fpath.exists():
                    fpath.unlink()
            else:
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_text(content, encoding="utf-8")

    def _compute_ruff_for_updates(self, updates: Mapping[str, str | None]) -> int:
        py_updates = {k: v for k, v in updates.items() if k.endswith(".py") and v is not None}
        if not py_updates:
            return 0
        with tempfile.TemporaryDirectory(prefix="foresight_ruff_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            paths: list[Path] = []
            for rel, code in py_updates.items():
                p = tmp_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(code or "", encoding="utf-8")
                paths.append(p)
            return run_ruff_error_count(paths, cwd=tmp_root)

    def _build_feature_dict(
        self,
        edit: ProposedEdit,
        blast_fan_in: int,
        blast_ok: int,
        blast_cyc: int,
        touched_symbols: tuple[str, ...],
        ruff_errors: int,
        *,
        exec_outcome: ExecutionOutcome | None = None,
    ) -> dict[str, Any]:
        diff_m = split_source_and_test_diff(edit.unified_diff)
        touched = set(diff_m.source_files) | set(diff_m.test_files) | set(edit.file_updates.keys())
        prog = compute_progress_score(
            localized_relevant_file=bool(diff_m.source_files or edit.file_updates),
            valid_repro_test_written=bool(diff_m.test_files),
            best_test_pass_improved=self._best_pass_rate > 0.0,
        )
        issue_cos = compute_issue_symbol_cosine(
            self.issue_text,
            edit.unified_diff or "\n".join(v or "" for v in edit.file_updates.values()),
            touched_symbols,
        )
        rec: dict[str, Any] = {
            "step_frac": round(min(1.0, edit.step_idx / float(MAX_STEP_BUDGET)), 4),
            "tokens_rem_frac": round(max(0.0, min(1.0, self.controller.budget_rem / float(MAX_TOKEN_BUDGET))), 4),
            "prev_exit_code": self._prev_exit_code,
            "prev_test_pass_rate": self._prev_pass_rate,
            "prev_tests_ran": self._prev_tests_ran,
            "prog_score": prog,
            "thrash_ratio_prev": compute_thrash_ratio(self._history_files, touched),
            "source_diff_lines": diff_m.source_diff_lines,
            "test_diff_lines": diff_m.test_diff_lines,
            "ast_parse_ok": blast_ok,
            "call_graph_fan_in": blast_fan_in,
            "cyclomatic_delta": blast_cyc,
            "ruff_new_errors": ruff_errors,
            "unrelated_file_scatter": diff_m.unrelated_file_scatter,
            "issue_symbol_cosine": issue_cos,
        }
        if exec_outcome is not None:
            tb_sim = compute_traceback_repeat_sim(self._prev_stderr, exec_outcome.stderr)
            rec.update(
                {
                    "post_exit_code": exec_outcome.exit_code,
                    "delta_tests_passed": exec_outcome.tests_passed - self._prev_passed,
                    "delta_tests_failed": exec_outcome.tests_failed - self._prev_failed,
                    "traceback_repeat_sim": tb_sim,
                }
            )
        return rec

    def step(
        self,
        edit: ProposedEdit,
        run_tests: Callable[[Path], ExecutionOutcome],
        *,
        propose_alternative: Callable[[], ProposedEdit] | None = None,
    ) -> AgentStepResult:
        """Intercept a proposed edit, enforce Pre-Commit 3-way gate, execute, and backtrack if needed."""
        probe_graph = self.ast_graph.clone()
        blast = probe_graph.update_files(edit.file_updates)
        ruff_errs = self._compute_ruff_for_updates(edit.file_updates)
        pre_rec = self._build_feature_dict(
            edit,
            blast.call_graph_fan_in,
            blast.ast_parse_ok,
            blast.cyclomatic_delta,
            blast.touched_symbols,
            ruff_errs,
        )
        self.last_pre_features = pre_rec
        pre_pred = self.pre_model.predict_one(pre_rec)

        active_node = self.controller.nodes[self.controller.active_node_id or "s0"]
        gate = self.controller.gate_proposed_action(
            v_pre=pre_pred.value,
            v_post_prev=active_node.v_post,
            sigma=pre_pred.sigma,
        )

        if gate.action == "VETO":
            fb = (
                f"[Foresight Pre-Commit Veto] Rejected edit '{edit.action_summary}': "
                f"{gate.reason} (ast_parse_ok={blast.ast_parse_ok}, fan_in={blast.call_graph_fan_in}, "
                f"ruff_errors={ruff_errs})."
            )
            self.context.messages.append({"role": "system", "content": fb})
            return AgentStepResult(
                decision="VETO",
                applied=False,
                backtracked_to_step=None,
                feedback_message=fb,
                v_pre=pre_pred.value,
                v_post=None,
                sigma=pre_pred.sigma,
                blast_radius=blast.call_graph_fan_in,
                execution=None,
            )

        if gate.action == "FORK":
            if propose_alternative is None:
                fb = (
                    f"[Foresight Blind-Spot Fork Required] High epistemic uncertainty "
                    f"(sigma={pre_pred.sigma:.3f}); supply a second candidate edit for 2-worktree evaluation."
                )
                self.context.messages.append({"role": "system", "content": fb})
                return AgentStepResult(
                    decision="FORK_REQUIRED",
                    applied=False,
                    backtracked_to_step=None,
                    feedback_message=fb,
                    v_pre=pre_pred.value,
                    v_post=None,
                    sigma=pre_pred.sigma,
                    blast_radius=blast.call_graph_fan_in,
                    execution=None,
                )
            alt_edit = propose_alternative()
            winner_edit, win_out = self.fork_and_select((edit, alt_edit), run_tests)
            win_blast = self.ast_graph.clone().update_files(winner_edit.file_updates)
            win_ruff = self._compute_ruff_for_updates(winner_edit.file_updates)
            self._apply_updates_to_dir(self.repo_dir, winner_edit.file_updates)
            self.ast_graph = ASTCallGraph.from_directory(self.repo_dir)
            selected_edit = winner_edit
            selected_blast = win_blast
            selected_ruff = win_ruff
            outcome = win_out
            decision = "FORK_SELECTED"
            feedback_message: str | None = (
                f"Selected winning worktree edit: {winner_edit.action_summary}"
            )
        else:
            # Apply edit to repo and execute test suite
            self._apply_updates_to_dir(self.repo_dir, edit.file_updates)
            self.ast_graph = probe_graph
            selected_edit = edit
            selected_blast = blast
            selected_ruff = ruff_errs
            outcome = run_tests(self.repo_dir)
            decision = "COMMIT"
            feedback_message = None

        self.controller.budget_rem = max(0.0, self.controller.budget_rem - selected_edit.tokens_spent)
        self.context.record_step_message(selected_edit.step_idx, "assistant", selected_edit.action_summary)

        post_rec = self._build_feature_dict(
            selected_edit,
            selected_blast.call_graph_fan_in,
            selected_blast.ast_parse_ok,
            selected_blast.cyclomatic_delta,
            selected_blast.touched_symbols,
            selected_ruff,
            exec_outcome=outcome,
        )
        self.last_post_features = post_rec
        post_pred = self.post_model.predict_one(post_rec)

        total_t = outcome.tests_passed + outcome.tests_failed
        tests_ran = 1 if total_t > 0 else 0
        cur_pass_rate = (outcome.tests_passed / float(total_t)) if total_t > 0 else self._prev_pass_rate
        improved = cur_pass_rate > self._best_pass_rate
        if improved:
            self._best_pass_rate = cur_pass_rate

        node = SearchNode(
            node_id=f"s{selected_edit.step_idx}",
            step_idx=selected_edit.step_idx,
            parent_id=active_node.node_id,
            v_post=post_pred.value,
            v_pre=pre_pred.value,
            p_pass=post_pred.p_pass,
            p_reg=post_pred.p_reg,
            q_hygiene=post_pred.q_hygiene,
            c_rem=post_pred.c_rem,
            sigma=pre_pred.sigma,
            prog_score=float(post_rec["prog_score"]),
            action_summary=selected_edit.action_summary,
            blast_radius=selected_blast.call_graph_fan_in,
            source_diff_lines=int(post_rec["source_diff_lines"]),
            test_diff_lines=int(post_rec["test_diff_lines"]),
        )
        self.controller.add_node(node)

        bt = self.controller.maybe_backtrack(node)
        if bt.should_backtrack and bt.target_step_idx is not None:
            target_tree = self._step_trees.get(bt.target_step_idx, self._step_trees[0])
            self._restore_git_checkpoint(target_tree)
            summary = self.context.rollback_to_step(
                target_step=bt.target_step_idx,
                aborted_step=selected_edit.step_idx,
                aborted_edit=selected_edit.action_summary,
                failure_trace=outcome.stderr or outcome.stdout,
                blast_radius=selected_blast.call_graph_fan_in,
            )
            self._prev_stderr = outcome.stderr
            return AgentStepResult(
                decision="BACKTRACKED",
                applied=False,
                backtracked_to_step=bt.target_step_idx,
                feedback_message=summary,
                v_pre=pre_pred.value,
                v_post=post_pred.value,
                sigma=pre_pred.sigma,
                blast_radius=selected_blast.call_graph_fan_in,
                execution=outcome,
            )

        # Snapshot verified checkpoint via non-polluting git write-tree (zero commits added to user branch!)
        self._step_trees[selected_edit.step_idx] = self._snapshot_tree()
        self._history_files.append(set(selected_edit.file_updates.keys()))
        self._prev_exit_code = outcome.exit_code
        self._prev_pass_rate = cur_pass_rate
        self._prev_tests_ran = tests_ran
        self._prev_passed = outcome.tests_passed
        self._prev_failed = outcome.tests_failed
        self._prev_stderr = outcome.stderr

        return AgentStepResult(
            decision=decision,
            applied=True,
            backtracked_to_step=None,
            feedback_message=feedback_message,
            v_pre=pre_pred.value,
            v_post=post_pred.value,
            sigma=pre_pred.sigma,
            blast_radius=selected_blast.call_graph_fan_in,
            execution=outcome,
        )

    def fork_and_select(
        self,
        candidates: tuple[ProposedEdit, ProposedEdit],
        run_tests: Callable[[Path], ExecutionOutcome],
    ) -> tuple[ProposedEdit, ExecutionOutcome]:
        """Evaluate two candidate edits in isolated git worktrees and return the higher-value winner."""
        best_edit = candidates[0]
        best_outcome = ExecutionOutcome(exit_code=1, tests_passed=0, tests_failed=1)
        best_v = -1e9

        try:
            for idx, cand in enumerate(candidates):
                wt = self.worktree_mgr.create_worktree(f"fork_{cand.step_idx}_{idx}", "HEAD")
                self._apply_updates_to_dir(wt.path, cand.file_updates)
                out = run_tests(wt.path)
                probe = self.ast_graph.clone().update_files(cand.file_updates)
                ruff_e = self._compute_ruff_for_updates(cand.file_updates)
                rec = self._build_feature_dict(
                    cand,
                    probe.call_graph_fan_in,
                    probe.ast_parse_ok,
                    probe.cyclomatic_delta,
                    probe.touched_symbols,
                    ruff_e,
                    exec_outcome=out,
                )
                pred = self.post_model.predict_one(rec)
                if pred.value > best_v:
                    best_v = pred.value
                    best_edit = cand
                    best_outcome = out
        finally:
            self.worktree_mgr.cleanup_all()

        return best_edit, best_outcome

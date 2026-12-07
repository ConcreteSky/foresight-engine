"""Measure exact LORO and 4-way offline-replay impact of cleaning same-step leaks L1-L4.

Single-threaded CPU-only execution (OMP/OPENBLAS/MKL/NUMEXPR = 1).
Reads:
- data/step_features.parquet
- data/foresight.duckdb
- data/ast_cache/
- artifacts/exp0b_benchmark.json
- artifacts/bootstrap_ci.json

Writes:
- paper/evidence/leak_impact.json
"""

from __future__ import annotations

import os

# Enforce strict single-threaded execution BEFORE importing numpy / sklearn / pandas
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bootstrap_ci as bci  # noqa: E402
import extract_features as ef  # noqa: E402
from foresight.ast_graph import ASTCallGraph, BlastRadiusResult  # noqa: E402
from foresight.baselines import evaluate_four_way_benchmark  # noqa: E402
from foresight.calibration import CalibrationResult, run_loro_calibration  # noqa: E402
from foresight.config import BacktrackConfig, BenchmarkConfig, GatingConfig, ModelConfig  # noqa: E402
from foresight.features import (  # noqa: E402
    MAX_TOKEN_BUDGET,
    compute_issue_symbol_cosine,
    compute_thrash_ratio,
    estimate_step_tokens,
    split_source_and_test_diff,
)
from foresight.model import ForesightPrediction, TabularPRMEnsemble  # noqa: E402
from foresight.schema import PRE_COMMIT_SCALAR_COLS  # noqa: E402
from foresight.store import TrajectoryStore  # noqa: E402
from foresight.tree_search import compute_progress_score  # noqa: E402


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error matching paper/evidence/scripts/03_loro_and_calibration.py."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def _query_non_edit_blast(graph: ASTCallGraph, touched: set[str]) -> BlastRadiusResult:
    """Exact non-edit branch from scripts/extract_features.py:485-499 (without SyntaxError-in-obs check)."""
    fan = 0
    for rel in touched:
        norm_rel = rel.replace("\\", "/").lstrip("./")
        summary = graph.files.get(norm_rel)
        if summary is not None:
            edges = graph.caller_edges_for({norm_rel}, set(summary.defined_symbols))
            fan += len({e["source"] for e in edges})
    return BlastRadiusResult(
        ast_parse_ok=1,
        syntax_error_count=0,
        call_graph_fan_in=fan,
        cyclomatic_delta=0,
        touched_symbols=(),
        impacted_files=(),
    )


def build_clean_feature_variants(
    base_records: list[dict[str, Any]],
    trajs: list[dict[str, Any]],
    cache_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build (as_is, clean_l1, clean_l2, clean_l3, clean_l4, all_clean) and exact row-change stats.

    Ground-truth targets (y_pass, y_reg, y_hygiene, y_rem_tokens, y_unverified_failure,
    step_tokens, resolved) are kept IDENTICAL across all variants for apples-to-apples evaluation.
    """
    n = len(base_records)
    idx_map: dict[tuple[str, int], int] = {
        (str(r["rollout_id"]), int(r["step_idx"])): i for i, r in enumerate(base_records)
    }

    # Per-variant patch dicts: row_idx -> {col: new_val}
    patches_l1: dict[int, dict[str, Any]] = {}
    patches_l2: dict[int, dict[str, Any]] = {}
    patches_l3: dict[int, dict[str, Any]] = {}
    patches_l4: dict[int, dict[str, Any]] = {}
    patches_all: dict[int, dict[str, Any]] = {}

    stats: dict[str, Any] = {
        "total_rows": n,
        "total_trajectories": len(trajs),
        "matched_rows": 0,
        "l1_prog_score_changed": 0,
        "l2_nonedit_syntaxerror_obs_rows": 0,
        "l2_nonedit_syntaxerror_obs_resolved_noreg": 0,
        "l2_ast_parse_ok_changed": 0,
        "l2_ruff_new_errors_changed": 0,
        "l2_call_graph_fan_in_changed": 0,
        "l3_tokens_rem_frac_changed": 0,
        "l3_rows_with_logged_tokens": 0,
        "l3_max_abs_diff": 0.0,
        "l3_mean_abs_diff": 0.0,
        "l4_last_step_with_model_patch": 0,
        "l4_last_step_no_action_diff": 0,
        "l4_last_step_has_action_diff": 0,
        "l4_any_scalar_feature_changed": 0,
        "l4_per_column_changed": {c: 0 for c in PRE_COMMIT_SCALAR_COLS},
        "all_clean_any_scalar_feature_changed": 0,
        "all_clean_per_column_changed": {c: 0 for c in PRE_COMMIT_SCALAR_COLS},
    }

    mem_cache: dict[tuple[str, str], ASTCallGraph] = {}
    l3_abs_diffs: list[float] = []

    for traj in trajs:
        rid = str(traj["rollout_id"])
        repo = str(traj["repo"])
        base_commit = str(traj.get("base_commit") or "HEAD")
        resolved = bool(traj["resolved"])
        issue_text = str(traj.get("problem_statement", ""))
        model_patch = str(traj.get("model_patch", ""))
        steps = list(traj.get("steps") or [])
        if not steps:
            steps = [
                {
                    "step_idx": 0,
                    "thought": "apply patch",
                    "action": "apply_patch",
                    "observation": "exit code: 0" if resolved else "FAILED",
                }
            ]
        total_steps = len(steps)

        per_step_tokens = [
            estimate_step_tokens(
                str(s.get("thought", "")),
                str(s.get("action", "")),
                str(s.get("observation", "")),
                s.get("tokens"),
            )
            for s in steps
        ]
        for s in steps:
            if s.get("tokens") is not None:
                stats["l3_rows_with_logged_tokens"] += 1

        # Load base_commit AST graph (cached per repo/base_commit)
        graph = ef._load_or_build_repo_graph(
            repo=repo,
            base_commit=base_commit,
            mirrors_dir=None,
            cache_dir=cache_dir,
            clone_missing=False,
            mem_cache=mem_cache,
        )

        prev_pass_rate = 0.0
        best_pass_rate = 0.0
        localized_asis = False
        has_repro_asis = False
        localized_clean_l4 = False
        has_repro_clean_l4 = False
        history_files: list[set[str]] = []
        current_open_file: str | None = None
        cum_tokens = 0.0

        for s_idx, step in enumerate(steps):
            row_i = idx_map[(rid, s_idx)]
            stats["matched_rows"] += 1
            rec = base_records[row_i]

            action = str(step.get("action", ""))
            obs = str(step.get("observation", ""))
            step_tok = per_step_tokens[s_idx]

            m_open = ef._OPEN_CMD_RE.search(action)
            if m_open:
                current_open_file = m_open.group(1).replace("\\", "/").lstrip("./")

            is_last_step = s_idx == total_steps - 1
            act_diff, act_snippets = ef._extract_step_python_edits(
                action, current_open_file=current_open_file
            )

            # As-Is diff & snippets
            if is_last_step and model_patch:
                step_diff_asis = model_patch
                mod_snippets_asis = ef._extract_code_from_diff(model_patch)
            else:
                step_diff_asis, mod_snippets_asis = act_diff, act_snippets

            diff_metrics_asis = split_source_and_test_diff(step_diff_asis)
            touched_asis = (
                set(diff_metrics_asis.source_files)
                | set(diff_metrics_asis.test_files)
                | set(mod_snippets_asis.keys())
            )
            if not touched_asis:
                touched_asis = set(ef._PY_FILE_RE.findall(action))

            if diff_metrics_asis.source_files or mod_snippets_asis:
                localized_asis = True
            if diff_metrics_asis.test_files or ef._TEST_CMD_RE.search(action):
                has_repro_asis = True

            # Clean-L4 tracking of localized / has_repro (strictly using act_diff, never model_patch)
            diff_metrics_act = split_source_and_test_diff(act_diff)
            touched_act = (
                set(diff_metrics_act.source_files)
                | set(diff_metrics_act.test_files)
                | set(act_snippets.keys())
            )
            if not touched_act:
                touched_act = set(ef._PY_FILE_RE.findall(action))

            if diff_metrics_act.source_files or act_snippets:
                localized_clean_l4 = True
            if diff_metrics_act.test_files or ef._TEST_CMD_RE.search(action):
                has_repro_clean_l4 = True

            # Pre-obs test progress state (strictly steps 0..t-1)
            best_before = best_pass_rate
            post_exit, passed, failed, post_stderr, tests_ran = ef._parse_obs_telemetry(action, obs)
            total_tests = passed + failed
            cur_pass_rate = (passed / float(total_tests)) if total_tests > 0 else prev_pass_rate
            improved = tests_ran == 1 and cur_pass_rate > best_pass_rate
            if improved:
                best_pass_rate = cur_pass_rate

            # --- L1: prog_score ---
            prog_asis = round(
                compute_progress_score(
                    localized_relevant_file=localized_asis,
                    valid_repro_test_written=has_repro_asis,
                    best_test_pass_improved=improved or best_pass_rate > 0.0,
                ),
                4,
            )
            prog_clean_l1 = round(
                compute_progress_score(
                    localized_relevant_file=localized_asis,
                    valid_repro_test_written=has_repro_asis,
                    best_test_pass_improved=best_before > 0.0,
                ),
                4,
            )
            if prog_clean_l1 != float(rec["prog_score"]):
                patches_l1[row_i] = {"prog_score": prog_clean_l1}
                stats["l1_prog_score_changed"] += 1

            # --- L2: non-edit SyntaxError in obs ---
            # Before updating graph for this step, compute clean non-edit blast if needed
            if not mod_snippets_asis and "SyntaxError" in obs:
                stats["l2_nonedit_syntaxerror_obs_rows"] += 1
                if resolved and int(rec["y_reg"]) == 0:
                    stats["l2_nonedit_syntaxerror_obs_resolved_noreg"] += 1
                clean_blast_l2 = _query_non_edit_blast(graph, touched_asis)
                l2_upd: dict[str, Any] = {}
                if int(rec["ast_parse_ok"]) != int(clean_blast_l2.ast_parse_ok):
                    l2_upd["ast_parse_ok"] = int(clean_blast_l2.ast_parse_ok)
                    stats["l2_ast_parse_ok_changed"] += 1
                if int(rec["ruff_new_errors"]) != 0:
                    l2_upd["ruff_new_errors"] = 0
                    stats["l2_ruff_new_errors_changed"] += 1
                if int(rec["call_graph_fan_in"]) != int(clean_blast_l2.call_graph_fan_in):
                    l2_upd["call_graph_fan_in"] = int(clean_blast_l2.call_graph_fan_in)
                    stats["l2_call_graph_fan_in_changed"] += 1
                if l2_upd:
                    patches_l2[row_i] = l2_upd

            # --- L3: tokens_rem_frac (strictly prior cum_tokens through t-1, no step_t obs) ---
            tok_rem_clean = round(max(0.0, min(1.0, 1.0 - cum_tokens / MAX_TOKEN_BUDGET)), 4)
            cum_tokens += step_tok
            old_tok_rem = float(rec["tokens_rem_frac"])
            diff_l3 = abs(tok_rem_clean - old_tok_rem)
            l3_abs_diffs.append(diff_l3)
            if tok_rem_clean != old_tok_rem:
                patches_l3[row_i] = {"tokens_rem_frac": tok_rem_clean}
                stats["l3_tokens_rem_frac_changed"] += 1

            # --- L4: last-step model_patch ---
            l4_upd: dict[str, Any] = {}
            all_upd: dict[str, Any] = {}
            if row_i in patches_l1:
                all_upd.update(patches_l1[row_i])
            if row_i in patches_l2:
                all_upd.update(patches_l2[row_i])
            if row_i in patches_l3:
                all_upd.update(patches_l3[row_i])

            if is_last_step and model_patch:
                stats["l4_last_step_with_model_patch"] += 1
                if act_diff:
                    stats["l4_last_step_has_action_diff"] += 1
                else:
                    stats["l4_last_step_no_action_diff"] += 1

                # Clone graph so we can evaluate act_snippets cleanly without mutating shared state
                g_clone_l4 = graph.clone()
                if act_snippets:
                    blast_l4_only = g_clone_l4.update_files(act_snippets)
                    blast_l4_all = blast_l4_only
                else:
                    # For L4-only, keep L2 behavior ("SyntaxError" in obs); for All-Clean, remove L2 too
                    blast_l4_all = _query_non_edit_blast(g_clone_l4, touched_act)
                    if "SyntaxError" in obs:
                        blast_l4_only = BlastRadiusResult(
                            ast_parse_ok=0,
                            syntax_error_count=1,
                            call_graph_fan_in=g_clone_l4.last_valid_fan_in,
                            cyclomatic_delta=0,
                            touched_symbols=(),
                            impacted_files=(),
                        )
                    else:
                        blast_l4_only = blast_l4_all

                thrash_act = compute_thrash_ratio(history_files, touched_act)
                issue_cos_l4_only = compute_issue_symbol_cosine(
                    issue_text, act_diff, blast_l4_only.touched_symbols
                )
                issue_cos_l4_all = compute_issue_symbol_cosine(
                    issue_text, act_diff, blast_l4_all.touched_symbols
                )
                prog_l4_only = round(
                    compute_progress_score(
                        localized_relevant_file=localized_clean_l4,
                        valid_repro_test_written=has_repro_clean_l4,
                        best_test_pass_improved=improved or best_pass_rate > 0.0,
                    ),
                    4,
                )
                prog_l4_all = round(
                    compute_progress_score(
                        localized_relevant_file=localized_clean_l4,
                        valid_repro_test_written=has_repro_clean_l4,
                        best_test_pass_improved=best_before > 0.0,
                    ),
                    4,
                )

                cand_l4_only = {
                    "source_diff_lines": int(diff_metrics_act.source_diff_lines),
                    "test_diff_lines": int(diff_metrics_act.test_diff_lines),
                    "unrelated_file_scatter": float(diff_metrics_act.unrelated_file_scatter),
                    "ast_parse_ok": int(blast_l4_only.ast_parse_ok),
                    "call_graph_fan_in": int(blast_l4_only.call_graph_fan_in),
                    "cyclomatic_delta": int(blast_l4_only.cyclomatic_delta),
                    "ruff_new_errors": int(blast_l4_only.syntax_error_count),
                    "issue_symbol_cosine": float(issue_cos_l4_only),
                    "thrash_ratio_prev": round(max(0.0, min(1.0, float(thrash_act))), 4),
                    "prog_score": prog_l4_only,
                }
                for k, v in cand_l4_only.items():
                    if rec[k] != v:
                        l4_upd[k] = v
                        stats["l4_per_column_changed"][k] += 1
                if l4_upd:
                    patches_l4[row_i] = l4_upd
                    stats["l4_any_scalar_feature_changed"] += 1

                cand_l4_all = {
                    "source_diff_lines": int(diff_metrics_act.source_diff_lines),
                    "test_diff_lines": int(diff_metrics_act.test_diff_lines),
                    "unrelated_file_scatter": float(diff_metrics_act.unrelated_file_scatter),
                    "ast_parse_ok": int(blast_l4_all.ast_parse_ok),
                    "call_graph_fan_in": int(blast_l4_all.call_graph_fan_in),
                    "cyclomatic_delta": int(blast_l4_all.cyclomatic_delta),
                    "ruff_new_errors": int(blast_l4_all.syntax_error_count),
                    "issue_symbol_cosine": float(issue_cos_l4_all),
                    "thrash_ratio_prev": round(max(0.0, min(1.0, float(thrash_act))), 4),
                    "prog_score": prog_l4_all,
                }
                for k, v in cand_l4_all.items():
                    all_upd[k] = v

            # Record all_clean diffs vs base_records
            cleaned_final: dict[str, Any] = {}
            for k, v in all_upd.items():
                if rec[k] != v:
                    cleaned_final[k] = v
                    if k in stats["all_clean_per_column_changed"]:
                        stats["all_clean_per_column_changed"][k] += 1
            if cleaned_final:
                patches_all[row_i] = cleaned_final
                stats["all_clean_any_scalar_feature_changed"] += 1

            # Advance graph & state along trajectory (strictly steps 0..t-1 for next step;
            # on non-last steps act_snippets == mod_snippets_asis)
            if not is_last_step and mod_snippets_asis:
                graph.update_files(mod_snippets_asis)
            history_files.append(touched_asis)
            prev_pass_rate = cur_pass_rate

    stats["l3_max_abs_diff"] = round(float(max(l3_abs_diffs)) if l3_abs_diffs else 0.0, 6)
    stats["l3_mean_abs_diff"] = round(float(np.mean(l3_abs_diffs)) if l3_abs_diffs else 0.0, 6)

    def _apply_patches(patches: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        out = list(base_records)
        for idx, upd in patches.items():
            rc = dict(out[idx])
            rc.update(upd)
            out[idx] = rc
        return out

    variants = {
        "as_is": base_records,
        "clean_l1": _apply_patches(patches_l1),
        "clean_l2": _apply_patches(patches_l2),
        "clean_l3": _apply_patches(patches_l3),
        "clean_l4": _apply_patches(patches_l4),
        "all_clean": _apply_patches(patches_all),
    }
    return variants, stats


def evaluate_loro_variant(
    name: str,
    records: list[dict[str, Any]],
    *,
    n_ensemble: int,
    mode: str = "pre",
) -> tuple[dict[str, Any], CalibrationResult, list[ForesightPrediction]]:
    """Run 10-fold repo-disjoint LORO with exact TabularPRMEnsemble and compute all metrics."""
    t0 = time.time()
    cfg = ModelConfig(n_ensemble=n_ensemble, use_aux_dynamics=False, random_seed=42)
    cal, oof_preds = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode=mode, config=cfg),
        gating_cfg=GatingConfig(),
    )
    elapsed = time.time() - t0

    y = np.asarray([int(r["y_unverified_failure"]) for r in records], dtype=np.int32)
    risk_comp = np.asarray([1.0 - p.p_pass + 0.5 * p.p_reg for p in oof_preds], dtype=np.float64)
    risk_raw = np.asarray([np.clip(1.0 - p.p_pass, 0.0, 1.0) for p in oof_preds], dtype=np.float64)

    auroc_comp = float(roc_auc_score(y, risk_comp))
    prauc_comp = float(average_precision_score(y, risk_comp))
    auroc_raw = float(roc_auc_score(y, risk_raw))
    prauc_raw = float(average_precision_score(y, risk_raw))

    # Calibration (ECE & Brier, before and after Platt scaling, matching 03_loro_and_calibration.py)
    lr = LogisticRegression(C=1.0, max_iter=500)
    lr.fit(risk_raw.reshape(-1, 1), y)
    cal_risk = lr.predict_proba(risk_raw.reshape(-1, 1))[:, 1]
    ece_before = compute_ece(y, risk_raw)
    ece_after = compute_ece(y, cal_risk)
    brier_before = float(brier_score_loss(y, risk_raw))
    brier_after = float(brier_score_loss(y, cal_risk))

    fold_aurocs = list(cal.per_repo_auroc.values())
    metrics = {
        "variant": name,
        "mode": mode,
        "n_ensemble": n_ensemble,
        "elapsed_sec": round(elapsed, 2),
        "auroc_composite": round(auroc_comp, 6),
        "auroc_composite_cal4": cal.overall_auroc,
        "auroc_1_minus_p_pass": round(auroc_raw, 6),
        "prauc_composite": round(prauc_comp, 6),
        "prauc_1_minus_p_pass": round(prauc_raw, 6),
        "per_fold_auroc_mean": round(float(np.mean(fold_aurocs)), 6),
        "per_fold_auroc_std_ddof1": round(float(np.std(fold_aurocs, ddof=1)), 6),
        "per_fold_auroc": cal.per_repo_auroc,
        "delta_veto": cal.delta_veto,
        "sigma_fork": cal.sigma_fork,
        "veto_precision": cal.veto_precision,
        "veto_recall_on_fail": cal.veto_recall_on_fail,
        "false_veto_rate_on_pass": cal.false_veto_rate_on_pass,
        "fork_rate": cal.fork_rate,
        "base_failure_rate": cal.base_failure_rate,
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "brier_before": round(brier_before, 6),
        "brier_after": round(brier_after, 6),
    }
    print(
        f"[{name} | mode={mode} | k={n_ensemble}] "
        f"AUROC(comp)={metrics['auroc_composite']:.4f}, "
        f"AUROC(1-p_pass)={metrics['auroc_1_minus_p_pass']:.4f}, "
        f"PR-AUC={metrics['prauc_composite']:.4f}, "
        f"veto_prec={metrics['veto_precision']:.4f}, "
        f"recall={metrics['veto_recall_on_fail']:.4f}, "
        f"fvr={metrics['false_veto_rate_on_pass']:.4f}, "
        f"fork={metrics['fork_rate']:.4f}, "
        f"ECE={metrics['ece_before']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return metrics, cal, oof_preds


def run_replay_and_bootstrap(
    records: list[dict[str, Any]],
    cal_pre: CalibrationResult,
    pre_oof: list[ForesightPrediction],
    post_oof: list[ForesightPrediction],
    *,
    token_budget: float = 40000.0,
) -> dict[str, Any]:
    """Run exact Exp0B 4-way benchmark + paired bootstrap CIs (B=2000, seed=42)."""
    tuned_gate = GatingConfig(
        delta_veto=cal_pre.delta_veto,
        sigma_fork=cal_pre.sigma_fork,
    )
    bench = evaluate_four_way_benchmark(
        records,
        pre_oof,
        post_oof,
        gating_cfg=tuned_gate,
        backtrack_cfg=BacktrackConfig(),
        bench_cfg=BenchmarkConfig(token_budget=token_budget, compute_env="local_cpu"),
    )
    boot = bci.compute_bootstrap_cis(bench, n_resamples=2000, seed=42)
    return {
        "calibrated_thresholds": {
            "delta_veto": cal_pre.delta_veto,
            "sigma_fork": cal_pre.sigma_fork,
            "veto_precision": cal_pre.veto_precision,
            "fork_rate": cal_pre.fork_rate,
        },
        "summaries": bench["summaries"],
        "bootstrap_ci": boot,
    }


def main() -> int:
    t_start = time.time()
    out_json = ROOT / "paper" / "evidence" / "leak_impact.json"
    parquet_path = ROOT / "data" / "step_features.parquet"
    duckdb_path = ROOT / "data" / "foresight.duckdb"
    cache_dir = ROOT / "data" / "ast_cache"

    print("Loading parquet and duckdb...", flush=True)
    base_records = TrajectoryStore.read_features_parquet(parquet_path)
    with TrajectoryStore(duckdb_path) as st:
        trajs = st.load_trajectories()
    print(
        f"Loaded {len(base_records)} step records and {len(trajs)} trajectories "
        f"in {time.time() - t_start:.1f}s",
        flush=True,
    )

    print("Building strictly pre-commit clean feature variants (L1-L4)...", flush=True)
    t_build = time.time()
    variants, row_stats = build_clean_feature_variants(base_records, trajs, cache_dir=cache_dir)
    print(f"Built variants in {time.time() - t_build:.1f}s", flush=True)
    print(json.dumps(row_stats, indent=2), flush=True)

    results: dict[str, Any] = {
        "protocol": {
            "single_threaded": True,
            "env_threads": {
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
            },
            "loro_folds": 10,
            "seed": 42,
            "bootstrap_resamples": 2000,
            "token_budget": 40000.0,
            "l3_formula": "round(max(0.0, min(1.0, 1.0 - cum_tokens_before_step_t / 40000.0)), 4)",
            "use_aux_dynamics_note": (
                "TabularPRMEnsemble(use_aux_dynamics=False) produces bit-for-bit identical "
                "p_pass, p_reg, q_hygiene, c_rem, value, sigma as use_aux_dynamics=True "
                "because each head uses an independent deterministic seed and bootstrap index."
            ),
        },
        "row_counts": row_stats,
        "loro_1member_ablation": {},
        "loro_5member_full": {},
        "replay_4way": {},
        "artifact_cross_check": {},
        "decision_rule": {},
    }

    # --- PART A: 1-member LORO across all 6 variants for exact single-leak attribution ---
    print("\n=== PART A: 1-member LORO across all 6 variants ===", flush=True)
    for vname in ("as_is", "clean_l1", "clean_l2", "clean_l3", "clean_l4", "all_clean"):
        m, _, _ = evaluate_loro_variant(vname, variants[vname], n_ensemble=1, mode="pre")
        results["loro_1member_ablation"][vname] = m

    base_1m_auc = results["loro_1member_ablation"]["as_is"]["auroc_composite"]
    for vname, m in results["loro_1member_ablation"].items():
        m["delta_auroc_vs_as_is"] = round(m["auroc_composite"] - base_1m_auc, 6)

    # Save intermediate checkpoint JSON so partial results are persisted safely
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # --- PART B: Full 5-member deployed LORO (pre + post) + 4-way Exp0B replay + bootstrap CIs ---
    print("\n=== PART B: Full 5-member deployed LORO + 4-way Exp0B replay ===", flush=True)
    for vname in ("as_is", "all_clean"):
        m_pre, cal_pre, pre_oof = evaluate_loro_variant(vname, variants[vname], n_ensemble=5, mode="pre")
        m_post, cal_post, post_oof = evaluate_loro_variant(vname, variants[vname], n_ensemble=5, mode="post")
        results["loro_5member_full"][vname] = {
            "pre": m_pre,
            "post": m_post,
        }
        replay_res = run_replay_and_bootstrap(
            variants[vname], cal_pre, pre_oof, post_oof, token_budget=40000.0
        )
        results["replay_4way"][vname] = replay_res
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compute 5-member deltas
    auc_asis = results["loro_5member_full"]["as_is"]["pre"]["auroc_composite"]
    auc_clean = results["loro_5member_full"]["all_clean"]["pre"]["auroc_composite"]
    delta_auroc_drop = round(auc_asis - auc_clean, 6)
    results["loro_5member_full"]["all_clean"]["pre"]["delta_auroc_vs_as_is"] = round(
        auc_clean - auc_asis, 6
    )

    # Cross-check As-Is against checked-in artifacts/bootstrap_ci.json
    art_boot_path = ROOT / "artifacts" / "bootstrap_ci.json"
    if art_boot_path.exists():
        art_boot = json.loads(art_boot_path.read_text(encoding="utf-8"))
        asis_boot = results["replay_4way"]["as_is"]["bootstrap_ci"]
        results["artifact_cross_check"] = {
            "policies_exact_match": art_boot.get("policies") == asis_boot.get("policies"),
            "paired_deltas_exact_match": art_boot.get("paired_deltas") == asis_boot.get("paired_deltas"),
        }

    # Check whether any paired bootstrap significance conclusion (p < 0.05 and sign of delta) flips
    asis_pairs = results["replay_4way"]["as_is"]["bootstrap_ci"]["paired_deltas"]
    clean_pairs = results["replay_4way"]["all_clean"]["bootstrap_ci"]["paired_deltas"]
    sig_checks: dict[str, Any] = {}
    any_flip = False
    for pair_k in asis_pairs:
        sig_checks[pair_k] = {}
        for metric_k in asis_pairs[pair_k]:
            a_m = asis_pairs[pair_k][metric_k]
            c_m = clean_pairs[pair_k][metric_k]
            a_sig = a_m["p_value"] < 0.05
            c_sig = c_m["p_value"] < 0.05
            a_sign = 1 if a_m["delta"] > 0 else (-1 if a_m["delta"] < 0 else 0)
            c_sign = 1 if c_m["delta"] > 0 else (-1 if c_m["delta"] < 0 else 0)
            flipped = (a_sig != c_sig) or (a_sig and c_sig and a_sign != c_sign)
            if flipped:
                any_flip = True
            sig_checks[pair_k][metric_k] = {
                "as_is_delta": a_m["delta"],
                "as_is_p": a_m["p_value"],
                "clean_delta": c_m["delta"],
                "clean_p": c_m["p_value"],
                "significance_or_sign_flipped": flipped,
            }

    results["decision_rule"] = {
        "auroc_as_is_5m": auc_asis,
        "auroc_all_clean_5m": auc_clean,
        "delta_auroc_drop_as_is_minus_clean": delta_auroc_drop,
        "delta_auroc_le_0_01": bool(delta_auroc_drop <= 0.01),
        "any_replay_significance_flipped": any_flip,
        "replay_significance_checks": sig_checks,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_json} (total {time.time() - t_start:.1f}s)", flush=True)
    print(json.dumps(results["decision_rule"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

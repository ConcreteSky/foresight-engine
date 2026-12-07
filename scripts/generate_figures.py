"""Generate 5 publication-grade 300 DPI PNG + SVG figures directly from real artifacts/.

Figures generated in ``docs/figures/``:
1. ``fig1_loro_auroc_and_calibration``: Per-fold LORO AUROC + Selective Risk-Coverage curve.
2. ``fig2_matched_token_benchmark``: 4-way Equal Token Cap (40k) Pareto comparison.
3. ``fig3_ablations``: Feature representation baseline (3-Feature LogReg vs. 15-Feature HGB vs. Gate 0A Target 0.72) and search policy ablations (Best-of-N vs. Depth-1 PRM vs. Full Foresight).
4. ``fig4_case_study_tree``: Real held-out bug showing unsteered collapse vs. Foresight Golden Path.
5. ``fig5_data_scaling``: Cross-repo LORO AUROC and ECE across 350, 750, and 1,500 issues.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Print-friendly clean scientific palette
BG = "#ffffff"
PANEL = "#f8fafc"
BORDER = "#cbd5e1"
TEXT = "#0f172a"
MUTED = "#475569"
GOLD = "#d97706"
EMERALD = "#15803d"
RED = "#dc2626"
BLUE = "#1d4ed8"
SLATE = "#64748b"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_loro_and_calibration(bench: dict[str, Any], out_dir: Path) -> None:
    cal = bench["loro_calibration"]
    per_fold = cal["per_repo_auroc"]
    curve = cal["risk_coverage_curve"]
    num_repos = bench.get("dataset_stats", {}).get("num_repos", 725)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    labels = list(per_fold.keys())
    vals = [float(per_fold[k]) for k in labels]
    colors = [EMERALD if v >= 0.72 else GOLD if v >= 0.65 else RED for v in vals]
    y_pos = np.arange(len(labels))

    ax1.barh(y_pos, vals, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.axvline(0.72, color=RED, linestyle="--", linewidth=1.2, label="Gate 0A Target (0.72)")
    ax1.axvline(
        float(cal["overall_auroc"]),
        color=BLUE,
        linestyle="-",
        linewidth=1.4,
        label=f"Overall LORO ({cal['overall_auroc']:.4f})",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.35, 0.92)
    ax1.set_xlabel("Cross-Repo AUROC (Pre-Commit M_pre)")
    ax1.set_title(f"A. 10-Fold Repo-Disjoint LORO AUROC ({num_repos} Repos)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.5)

    cov = [pt["coverage"] * 100.0 for pt in curve]
    risk = [pt["selective_risk"] * 100.0 for pt in curve]
    ax2.plot(cov, risk, marker="o", color=BLUE, linewidth=2.2, markersize=5.5, label="Selective Risk (%)")
    ax2.fill_between(cov, 0, risk, color=BLUE, alpha=0.10)
    ax2.axvline(85.0, color=GOLD, linestyle="--", linewidth=1.2, label="Calibrated 15% Fork Cap")
    ax2.set_xlabel("Prediction Coverage (% Steps Accepted Without Fork)")
    ax2.set_ylabel("Selective Risk (% Misclassified)")
    ax2.set_title("B. Selective Risk-Coverage Curve (Epistemic σ)")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Execution-Grounded Foresight Engine: Cross-Repo Generalization & Selective Calibration",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig1_loro_auroc_and_calibration")


def plot_fig2_matched_token_benchmark(bench: dict[str, Any], out_dir: Path) -> None:
    four = bench["four_way_benchmark"]
    num_issues = bench.get("dataset_stats", {}).get("num_issues", 1500)
    order = ["strong_heuristic", "matched_token_best_of_n", "depth1_prm", "foresight_tree_search"]
    names = ["Strong\nHeuristic", "Best-of-N\n(40k cap)", "Depth-1\nPRM", "Foresight Tree\nSearch (Full)"]
    reg_rates = [four[k]["regression_rate"] * 100.0 for k in order]
    clean_rates = [four[k]["clean_pass_rate"] * 100.0 for k in order]
    steps = [four[k]["mean_steps"] for k in order]
    tokens = [four[k]["mean_tokens_used"] / 1000.0 for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(order))
    w = 0.36

    b1 = ax1.bar(x - w / 2, reg_rates, width=w, color=RED, alpha=0.85, label="Regression Rate (%) ↓")
    b2 = ax1.bar(x + w / 2, clean_rates, width=w, color=EMERALD, alpha=0.90, label="Clean-Pass Rate (%) ↑")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.8)
    ax1.set_ylim(0, max(max(reg_rates), max(clean_rates)) + 5)
    ax1.set_ylabel("Percentage of Held-Out Issues (%)")
    ax1.set_title(f"A. 4-Way Equal Token Cap Outcomes ({num_issues:,} Issues, 40k Budget)")
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Pareto view: Mean Tokens (k) vs. Regression Rate (bubble size ~ steps)
    palette = [SLATE, RED, GOLD, EMERALD]
    offsets = [(8, 8), (-85, -14), (8, -14), (-115, 10)]
    for i, label in enumerate(names):
        ax2.scatter(
            tokens[i],
            reg_rates[i],
            s=steps[i] * 3.0,
            color=palette[i],
            edgecolors="#0f172a",
            linewidth=1.2,
            alpha=0.9,
            zorder=4,
        )
        ax2.annotate(
            label.replace("\n", " "),
            (tokens[i], reg_rates[i]),
            xytext=offsets[i],
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if i == 3 else "normal",
        )
    ax2.set_xlim(min(tokens) - 3.0, max(tokens) + 5.0)
    ax2.set_ylim(min(reg_rates) - 1.0, max(reg_rates) + 1.2)
    ax2.set_xlabel("Mean Tokens (k) per Issue (Lower = Cheaper)")
    ax2.set_ylabel("Test Regression Rate (%) (Lower = Safer)")
    ax2.set_title("B. Efficiency-Safety Pareto Frontier (Ideal: Bottom-Left)")
    ax2.grid(True, alpha=0.7)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_matched_token_benchmark")


def plot_fig3_ablations(bench: dict[str, Any], out_dir: Path) -> None:
    tr = bench.get("training_report", {})
    tab = tr.get("tabular_baseline", {})
    logreg_3f = float(tr.get("trivial_logistic_baseline", {}).get("three_feature_auroc", 0.6667))
    hgb_15f = float(tab.get("overall_auroc", 0.7022))
    gate_target = float(tr.get("hard_gate_0a_target_auroc", 0.72))
    four = bench["four_way_benchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Representation & Baseline Ablation
    ab_labels = [
        "3-Feature\nLogReg",
        "15-Feature\nHGB",
        f"Gate 0A Target\n({gate_target:.2f})",
    ]
    ab_vals = [logreg_3f, hgb_15f, gate_target]
    ab_colors = [SLATE, BLUE, GOLD]
    bars = ax1.bar(ab_labels, ab_vals, color=ab_colors, edgecolor="#0f172a", linewidth=0.7, width=0.52)
    bars[2].set_hatch("//")
    bars[2].set_alpha(0.55)
    for bar, v in zip(bars, ab_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=8.5)
    ax1.set_ylim(0.55, 0.78)
    ax1.set_ylabel("Cross-Repo LORO AUROC")
    ax1.set_title("A. Feature Representation & Baseline Ablation")
    ax1.grid(axis="y", alpha=0.7)

    # Right: Search Policy Ablation (Best-of-N -> Depth-1 PRM -> Full Tree Search)
    p_labels = ["Best-of-N\n(40k cap)", "Depth-1 PRM\n(Pre-Commit Only)", "Full Foresight\n(Backtrack + Fork)"]
    p_keys = ["matched_token_best_of_n", "depth1_prm", "foresight_tree_search"]
    p_reg = [four[k]["regression_rate"] * 100.0 for k in p_keys]
    p_steps = [four[k]["mean_steps"] for k in p_keys]

    x = np.arange(len(p_labels))
    w = 0.35
    ax2.bar(x - w / 2, p_reg, width=w, color=RED, alpha=0.85, label="Regression Rate (%)")
    ax2.bar(x + w / 2, p_steps, width=w, color=BLUE, alpha=0.85, label="Mean Executed Steps")
    for i in range(len(p_labels)):
        ax2.text(x[i] - w / 2, p_reg[i] + 1.5, f"{p_reg[i]:.1f}%", ha="center", fontsize=8)
        ax2.text(x[i] + w / 2, p_steps[i] + 1.5, f"{p_steps[i]:.1f}", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels, fontsize=8.8)
    ax2.set_ylim(0, max(max(p_reg), max(p_steps)) + 18)
    ax2.set_ylabel("Regression Rate (%) / Mean Steps")
    ax2.set_title("B. Component Ablation: Depth-1 PRM vs. Full Tree Search")
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig3_ablations")


def plot_fig4_case_study(trajs: dict[str, Any], out_dir: Path) -> None:
    items = trajs.get("trajectories", [])
    # Pick a real held-out issue that has both a resolved golden rollout and unresolved sibling rollouts
    chosen = next(
        (
            t
            for t in items
            if t.get("has_resolved_rollout")
            and any(not n["ground_truth_resolved"] for n in t.get("nodes", []))
        ),
        items[0],
    )

    by_rollout: dict[str, list[dict[str, Any]]] = {}
    for n in chosen["nodes"]:
        by_rollout.setdefault(n["rollout_id"], []).append(n)
    for r in by_rollout.values():
        r.sort(key=lambda x: x["step_idx"])

    golden_r = next((r for r in by_rollout.values() if r[-1]["ground_truth_resolved"]), None)
    failed_rs = [r for r in by_rollout.values() if not r[-1]["ground_truth_resolved"]][:2]

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    if golden_r:
        xs = [n["step_idx"] + 1 for n in golden_r]
        ys = [n["p_pass"] * 100.0 for n in golden_r]
        sig = [n["sigma"] * 100.0 for n in golden_r]
        ax.plot(
            xs,
            ys,
            marker="o",
            color=EMERALD,
            linewidth=2.4,
            label=f"Golden Path ({golden_r[0]['rollout_id']} · RESOLVED)",
        )
        ax.fill_between(
            xs,
            np.clip(np.array(ys) - np.array(sig), 0, 100),
            np.clip(np.array(ys) + np.array(sig), 0, 100),
            color=EMERALD,
            alpha=0.14,
        )

    for idx_f, fr in enumerate(failed_rs):
        xs = [n["step_idx"] + 1 for n in fr]
        ys = [n["p_pass"] * 100.0 for n in fr]
        style = "--" if idx_f == 0 else ":"
        color = RED if idx_f == 0 else SLATE
        ax.plot(
            xs,
            ys,
            marker="x",
            linestyle=style,
            color=color,
            linewidth=2.0,
            label=f"Unsteered Sibling ({fr[0]['rollout_id']} · UNRESOLVED)",
        )
        # Mark first VETO decision on failed branch
        veto_node = next((n for n in fr if n["gate_action"] == "VETO"), None)
        if veto_node:
            ax.scatter(
                [veto_node["step_idx"] + 1],
                [veto_node["p_pass"] * 100.0],
                s=95,
                color=GOLD,
                edgecolors="#0f172a",
                zorder=5,
            )
            ax.annotate(
                "Foresight VETO",
                (veto_node["step_idx"] + 1, veto_node["p_pass"] * 100.0),
                xytext=(8, 10),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=GOLD,
            )

    ax.set_xlabel("Coding Trajectory Step Index")
    ax.set_ylabel("Pre-Commit Predicted Survival Probability p_pass (%)")
    ax.set_title(
        f"Real Held-Out Case Study: {chosen['instance_id']} ({chosen['repo']})\n"
        "Pre-Commit Risk Trajectory Separating Golden Path from Unresolved Collapse"
    )
    ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig4_case_study_tree")


def plot_fig5_data_scaling(art_dir: Path, out_dir: Path) -> None:
    sc_path = art_dir / "exp0a" / "scaling_curve.json"
    if not sc_path.exists():
        return
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    pts = sc.get("points", [])
    if len(pts) < 2:
        return

    xs = [int(p["scale_issues"]) for p in pts]
    aurocs = [float(p["loro_auroc"]) for p in pts]
    eces = [float(p["ece"]) for p in pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(xs, aurocs, marker="o", color=BLUE, linewidth=2.2)
    for x, y in zip(xs, aurocs):
        ax1.annotate(f"{y:.4f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax1.set_xlabel("Held-Out Dataset Scale (Issues)")
    ax1.set_ylabel("10-Fold LORO Cross-Repo AUROC")
    ax1.set_title("A. Cross-Repo AUROC vs. Issue Scale")
    ax1.set_ylim(max(0.55, min(aurocs) - 0.04), min(0.85, max(aurocs) + 0.04))
    ax1.grid(True, alpha=0.7)

    ax2.plot(xs, eces, marker="s", color=EMERALD, linewidth=2.2)
    for x, y in zip(xs, eces):
        ax2.annotate(f"{y:.4f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax2.set_xlabel("Held-Out Dataset Scale (Issues)")
    ax2.set_ylabel("Expected Calibration Error (ECE)")
    ax2.set_title("B. Calibration Error (ECE) vs. Issue Scale")
    ax2.set_ylim(0, max(eces) * 1.35 + 0.002)
    ax2.grid(True, alpha=0.7)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig5_data_scaling")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate figures from artifacts/.")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--out-dir", default="docs/figures")
    args = parser.parse_args()

    _apply_style()
    art = Path(args.artifacts_dir)
    out = Path(args.out_dir)

    bench = json.loads((art / "benchmarks.json").read_text(encoding="utf-8"))
    trajs = json.loads((art / "trajectories.json").read_text(encoding="utf-8"))

    plot_fig1_loro_and_calibration(bench, out)
    plot_fig2_matched_token_benchmark(bench, out)
    plot_fig3_ablations(bench, out)
    plot_fig4_case_study(trajs, out)
    plot_fig5_data_scaling(art, out)

    generated = sorted(p.name for p in out.glob("fig*.*"))
    print(json.dumps({"out_dir": str(out), "generated_files": generated}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

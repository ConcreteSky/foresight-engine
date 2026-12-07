"""Build strictly monochrome, publication-grade vector PDF figures for the Foresight Engine paper.

Source files per figure (all figures read directly from these files; zero synthetic values):
- fig2_scaling_curve.pdf:
    - artifacts/exp0a/scaling_curve.json
    - artifacts/exp0a/tabular_baseline.json
    - artifacts/benchmarks.json
- fig3_risk_coverage.pdf:
    - artifacts/exp0a/tabular_baseline.json
- fig4_replay_benchmark.pdf:
    - artifacts/bootstrap_ci.json
- fig5_model_ablations.pdf:
    - artifacts/exp0a/tabular_baseline.json
    - artifacts/exp0a/ablations_and_targets.json
    - artifacts/exp0a/neural_ensemble.json
    - artifacts/exp0a/semantic_scalars_ablation.json
    - artifacts/benchmarks.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
OUT_DIR = Path(__file__).resolve().parent

BLACK = "#000000"
WHITE = "#ffffff"
DARK_GRAY = "#444444"
MID_GRAY = "#777777"
LIGHT_GRAY = "#cccccc"
GRID_GRAY = "#dddddd"


def configure_matplotlib() -> None:
    """Configure strictly monochrome serif/Computer-Modern publication defaults."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.8,
            "axes.edgecolor": BLACK,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "text.color": BLACK,
            "grid.color": GRID_GRAY,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )


def load_json(rel_path: str) -> dict:
    with (REPO_ROOT / rel_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=BLACK,
    )


def save_figure(fig: plt.Figure, filename: str, preview_dir: Path | None = None) -> Path:
    out_pdf = OUT_DIR / filename
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_png = preview_dir / filename.replace(".pdf", ".png")
        fig.savefig(out_png, format="png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_pdf


def build_fig2(preview_dir: Path | None = None) -> Path:
    """Two-panel scaling curve: (a) LORO AUROC vs issues, (b) Veto Precision & ECE vs issues."""
    scaling = load_json("artifacts/exp0a/scaling_curve.json")
    tabular = load_json("artifacts/exp0a/tabular_baseline.json")
    benchmarks = load_json("artifacts/benchmarks.json")

    points = scaling["points"]
    issues = [p["scale_issues"] for p in points]
    aurocs = [p["loro_auroc"] for p in points]
    veto_precs = [p["veto_precision"] for p in points]
    eces = [p["ece"] for p in points]

    target_auroc = float(tabular["hard_gate_0a_target_auroc"])
    logreg_3f = float(
        benchmarks["training_report"]["trivial_logistic_baseline"]["three_feature_auroc"]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    fig.subplots_adjust(wspace=0.38)

    # Panel (a): Cross-repo LORO AUROC
    ax1.plot(
        issues,
        aurocs,
        color=BLACK,
        linestyle="-",
        linewidth=1.2,
        marker="o",
        markersize=4.5,
        markerfacecolor=BLACK,
        markeredgecolor=BLACK,
        label="15-feat Tabular PRM",
        zorder=3,
    )
    ax1.axhline(
        target_auroc,
        color=DARK_GRAY,
        linestyle="--",
        linewidth=1.0,
        label=f"Pre-reg. target ({target_auroc:.2f})",
        zorder=2,
    )
    ax1.axhline(
        logreg_3f,
        color=MID_GRAY,
        linestyle=":",
        linewidth=1.1,
        label=f"3-feat LogReg ({logreg_3f:.4f})",
        zorder=2,
    )

    offsets_a = [(0, 9), (-4, 8), (-4, 8)]
    ha_a = ["center", "right", "right"]
    for x, y, (dx, dy), ha in zip(issues, aurocs, offsets_a, ha_a):
        ax1.annotate(
            f"{y:.4f}",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            ha=ha,
            va="bottom",
            color=BLACK,
        )

    ax1.set_xticks(issues)
    ax1.set_xticklabels([f"{n:,}" for n in issues])
    ax1.set_xlim(160, 1650)
    ax1.set_ylim(0.625, 0.732)
    ax1.set_xlabel("Issues ($N$)")
    ax1.set_ylabel("Cross-Repo LORO AUROC")
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.grid(True, axis="y", linestyle="-", linewidth=0.5, color=GRID_GRAY)
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor=WHITE,
        framealpha=1.0,
        edgecolor="none",
        handlelength=1.8,
    )
    add_panel_label(ax1, "(a)", x=-0.18, y=1.03)

    # Panel (b): Veto precision (left y-axis) and ECE (right y-axis)
    l1 = ax2.plot(
        issues,
        veto_precs,
        color=BLACK,
        linestyle="-",
        linewidth=1.2,
        marker="o",
        markersize=4.5,
        markerfacecolor=BLACK,
        markeredgecolor=BLACK,
        label="Veto precision",
        zorder=3,
    )
    ax2.set_xticks(issues)
    ax2.set_xticklabels([f"{n:,}" for n in issues])
    ax2.set_xlim(160, 1650)
    ax2.set_ylim(0.964, 0.996)
    ax2.set_xlabel("Issues ($N$)")
    ax2.set_ylabel("Veto Precision", color=BLACK)
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax2.grid(True, axis="y", linestyle="-", linewidth=0.5, color=GRID_GRAY)

    vp_offsets = [(0, 9), (-4, 7), (-4, 7)]
    vp_ha = ["center", "right", "right"]
    for x, y, (dx, dy), ha in zip(issues, veto_precs, vp_offsets, vp_ha):
        ax2.annotate(
            f"{y:.4f}",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            ha=ha,
            va="bottom",
            color=BLACK,
        )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(DARK_GRAY)
    ax2_r.spines["right"].set_linewidth(0.8)
    ax2_r.tick_params(axis="y", colors=DARK_GRAY)

    l2 = ax2_r.plot(
        issues,
        eces,
        color=DARK_GRAY,
        linestyle="--",
        linewidth=1.1,
        marker="s",
        markersize=4.2,
        markerfacecolor=WHITE,
        markeredgecolor=DARK_GRAY,
        label="ECE (before Platt)",
        zorder=3,
    )
    ece_min, ece_max = min(eces), max(eces)
    ax2_r.set_ylim(max(0.0, ece_min - 0.0010), ece_max + 0.0032)
    ax2_r.set_yticks([0.0055, 0.0065, 0.0075, 0.0085])
    ax2_r.set_ylabel("Expected Calibration Error (ECE)", color=DARK_GRAY)
    ax2_r.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))

    ece_offsets = [(4, -7), (0, -8), (-4, -7)]
    ece_ha = ["left", "center", "right"]
    for x, y, (dx, dy), ha in zip(issues, eces, ece_offsets, ece_ha):
        ax2_r.annotate(
            f"{y:.4f}",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            ha=ha,
            va="top",
            color=DARK_GRAY,
        )

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, loc="upper left", frameon=False, handlelength=1.8)
    add_panel_label(ax2, "(b)", x=-0.18, y=1.03)

    return save_figure(fig, "fig2_scaling_curve.pdf", preview_dir)


def build_fig3(preview_dir: Path | None = None) -> Path:
    """Two-panel calibration figure: (a) Risk-coverage curve, (b) Per-fold LORO AUROC."""
    tabular = load_json("artifacts/exp0a/tabular_baseline.json")
    tb = tabular["tabular_baseline"]
    rc = tb["risk_coverage_curve"]
    coverages = [p["coverage"] for p in rc]
    risks = [p["selective_risk"] for p in rc]

    per_fold = tb["per_repo_auroc"]
    fold_labels = [str(i + 1) for i in range(len(per_fold))]
    fold_vals = list(per_fold.values())
    overall_auroc = float(tb["overall_auroc"])
    target_auroc = float(tabular["hard_gate_0a_target_auroc"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Selective risk-coverage curve
    ax1.plot(
        coverages,
        risks,
        color=BLACK,
        linestyle="-",
        linewidth=1.2,
        marker="o",
        markersize=4.2,
        markerfacecolor=BLACK,
        markeredgecolor=BLACK,
        zorder=3,
    )
    ax1.annotate(
        f"{risks[0]:.4f}",
        xy=(coverages[0], risks[0]),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=7.8,
        ha="left",
        va="top",
        color=BLACK,
    )
    ax1.annotate(
        f"{risks[-1]:.4f}",
        xy=(coverages[-1], risks[-1]),
        xytext=(-6, 6),
        textcoords="offset points",
        fontsize=7.8,
        ha="right",
        va="bottom",
        color=BLACK,
    )
    ax1.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlim(0.05, 1.06)
    ax1.set_ylim(0.0, 0.060)
    ax1.set_xlabel("Coverage (lowest-$\\sigma$ fraction)")
    ax1.set_ylabel("Selective Risk")
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.grid(True, linestyle="-", linewidth=0.5, color=GRID_GRAY)
    add_panel_label(ax1, "(a)", x=-0.16, y=1.03)

    # Panel (b): Per-fold LORO AUROC dot-stem plot
    x_pos = list(range(1, len(fold_vals) + 1))
    y_base = 0.64
    for x, y in zip(x_pos, fold_vals):
        ax2.plot([x, x], [y_base, y], color=MID_GRAY, linewidth=1.0, zorder=2)
    ax2.scatter(
        x_pos,
        fold_vals,
        color=BLACK,
        s=22,
        zorder=4,
    )
    ax2.axhline(
        overall_auroc,
        color=DARK_GRAY,
        linestyle="--",
        linewidth=1.0,
        label=f"Pooled OOF ({overall_auroc:.4f})",
        zorder=3,
    )
    ax2.axhline(
        target_auroc,
        color=BLACK,
        linestyle=":",
        linewidth=1.1,
        label=f"Pre-reg. target ({target_auroc:.2f})",
        zorder=3,
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(fold_labels)
    ax2.set_xlim(0.3, 10.7)
    ax2.set_ylim(y_base, 0.790)
    ax2.set_xlabel("LORO Fold (725 repos total)")
    ax2.set_ylabel("Fold AUROC")
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.grid(True, axis="y", linestyle="-", linewidth=0.5, color=GRID_GRAY)
    ax2.legend(loc="upper right", frameon=False, handlelength=1.8)
    add_panel_label(ax2, "(b)", x=-0.16, y=1.03)

    return save_figure(fig, "fig3_risk_coverage.pdf", preview_dir)


def build_fig4(preview_dir: Path | None = None) -> Path:
    """Three-panel replay benchmark dot-and-whisker plot with 95% bootstrap CIs."""
    boot = load_json("artifacts/bootstrap_ci.json")
    policies = boot["policies"]

    order = [
        ("strong_heuristic", "Strong Heuristic"),
        ("matched_token_best_of_n", "Best-of-$N$"),
        ("depth1_prm", "Depth-1 PRM"),
        ("foresight_tree_search", "Foresight Tree Search"),
    ]
    y_pos = list(range(len(order)))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True)
    fig.subplots_adjust(wspace=0.16)

    panels = [
        ("(a)", "Clean Pass Rate (%)", "clean_pass_rate", "clean_pass_ci95", 100.0, (4.5, 13.5), "%.2f%%"),
        ("(b)", "Regression Rate (%)", "regression_rate", "regression_ci95", 100.0, (1.0, 11.4), "%.2f%%"),
        ("(c)", "Mean Tokens Used (k)", "mean_tokens", "mean_tokens_ci95", 0.001, (2.5, 43.5), None),
    ]

    for idx, (ax, (plabel, xlabel, key, ci_key, scale, xlim, fmt)) in enumerate(zip(axes, panels)):
        for y, (pkey, _) in zip(y_pos, order):
            entry = policies[pkey]
            val = float(entry[key]) * scale
            lo, hi = [float(v) * scale for v in entry[ci_key]]
            marker = "D" if pkey == "foresight_tree_search" else "o"
            mfc = BLACK if pkey == "foresight_tree_search" else WHITE
            ax.errorbar(
                val,
                y,
                xerr=[[val - lo], [hi - val]],
                fmt=marker,
                color=BLACK,
                markerfacecolor=mfc,
                markeredgecolor=BLACK,
                markersize=4.5,
                elinewidth=1.0,
                capsize=2.8,
                capthick=0.9,
                zorder=3,
            )
            if fmt is not None:
                text_val = fmt % val
            else:
                text_val = f"{float(entry[key]):,.1f}"
            ax.annotate(
                text_val,
                xy=(val, y),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=7.2,
                ha="center",
                va="bottom",
                color=BLACK,
            )

        if key == "mean_tokens":
            ax.set_xticks([10, 20, 30, 40])
            ax.axvline(40.0, color=DARK_GRAY, linestyle=":", linewidth=1.0, zorder=2)
            ax.text(
                39.3,
                0.05,
                "40k cap",
                fontsize=7.0,
                color=DARK_GRAY,
                ha="right",
                va="bottom",
                rotation=90,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.65, len(order) - 0.35)
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", linestyle="-", linewidth=0.5, color=GRID_GRAY)
        add_panel_label(ax, plabel, x=-0.04, y=1.04)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([label for _, label in order])
    axes[0].invert_yaxis()

    return save_figure(fig, "fig4_replay_benchmark.pdf", preview_dir)


def build_fig5(preview_dir: Path | None = None) -> Path:
    """Two-panel horizontal dot-plot: (a) model LORO AUROCs, (b) drop-one-group ablations."""
    tabular = load_json("artifacts/exp0a/tabular_baseline.json")
    ablat = load_json("artifacts/exp0a/ablations_and_targets.json")
    neural = load_json("artifacts/exp0a/neural_ensemble.json")
    sem = load_json("artifacts/exp0a/semantic_scalars_ablation.json")

    cm = float(ablat["deployed_models"]["content_only_masked_deployed_5member"]["composite_auroc"])
    tb_lr = ablat["trivial_baselines"]
    dga = ablat["drop_one_group_ablations"]
    full15_1s_val = float(dga["full_15"]["auroc"])
    full15_1s_str = f"{full15_1s_val:.4f}"

    target_auroc = float(tabular["hard_gate_0a_target_auroc"])

    models_a = [
        ("Content-Only Masked", cm, f"{cm:.4f}"),
        (
            "2-feat LogReg (step+diff)",
            float(tb_lr["step_difftotal_2feat"]["auroc"]),
            f"{float(tb_lr['step_difftotal_2feat']['auroc']):.4f}",
        ),
        (
            "2-feat LogReg (step+src)",
            float(tb_lr["step_source_2feat"]["auroc"]),
            f"{float(tb_lr['step_source_2feat']['auroc']):.4f}",
        ),
        (
            "3-feat LogReg",
            float(tb_lr["step_source_testratio_3feat"]["auroc"]),
            f"{float(tb_lr['step_source_testratio_3feat']['auroc']):.4f}",
        ),
        (
            "Colab Neural (No Aux, pre-fix)",
            float(neural["neural_ensemble"]["overall_auroc_no_aux"]),
            f"{float(neural['neural_ensemble']['overall_auroc_no_aux']):.4f}",
        ),
        (
            "Colab Neural (With Aux, pre-fix)",
            float(neural["neural_ensemble"]["overall_auroc"]),
            f"{float(neural['neural_ensemble']['overall_auroc']):.4f}",
        ),
        (
            "Colab 15-feat Tabular (pre-fix)",
            float(sem["tabular_15_auroc"]),
            f"{float(sem['tabular_15_auroc']):.4f}",
        ),
        (
            "Colab 15+3 bge-small (pre-fix)",
            float(sem["tabular_15_plus_3_bge_cos_auroc"]),
            f"{float(sem['tabular_15_plus_3_bge_cos_auroc']):.4f}",
        ),
        (
            "Local 15-feat Tabular (clean)",
            float(tabular["tabular_baseline"]["overall_auroc"]),
            f"{float(tabular['tabular_baseline']['overall_auroc']):.4f}",
        ),
    ]

    ablations_b = [
        (
            "Drop Progress/Budget",
            float(dga["drop_progress_budget"]["auroc"]),
            f"{float(dga['drop_progress_budget']['auroc']):.4f}",
        ),
        (
            "Drop Static/AST",
            float(dga["drop_static_ast"]["auroc"]),
            f"{float(dga['drop_static_ast']['auroc']):.4f}",
        ),
        (
            "Drop Prior Exec",
            float(dga["drop_prior_telemetry"]["auroc"]),
            f"{float(dga['drop_prior_telemetry']['auroc']):.4f}",
        ),
        ("Full 15 Features", full15_1s_val, full15_1s_str),
        (
            "Drop Diff/Hygiene",
            float(dga["drop_diff_hygiene"]["auroc"]),
            f"{float(dga['drop_diff_hygiene']['auroc']):.4f}",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    fig.subplots_adjust(wspace=0.72)

    # Panel (a)
    y_a = list(range(len(models_a)))
    for y, (name, val, val_str) in zip(y_a, models_a):
        ax1.plot([0.50, val], [y, y], color=LIGHT_GRAY, linewidth=0.9, zorder=1)
        is_local = "Local 15-feat Tabular" in name
        ax1.scatter(
            val,
            y,
            color=BLACK,
            facecolor=BLACK if is_local else WHITE,
            edgecolor=BLACK,
            linewidth=1.0,
            s=28 if is_local else 24,
            zorder=3,
        )
        ax1.annotate(
            val_str,
            xy=(val, y),
            xytext=(-6, 0),
            textcoords="offset points",
            fontsize=7.3,
            ha="right",
            va="center",
            color=BLACK,
            bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.6),
        )

    ax1.axvline(target_auroc, color=DARK_GRAY, linestyle="--", linewidth=1.0, zorder=2)
    ax1.text(
        target_auroc + 0.002,
        0.1,
        f"Target ({target_auroc:.2f})",
        fontsize=7.2,
        color=DARK_GRAY,
        ha="left",
        va="bottom",
        rotation=90,
    )
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([m[0] for m in models_a])
    ax1.set_xlim(0.50, 0.735)
    ax1.set_ylim(-0.6, len(models_a) - 0.4)
    ax1.set_xlabel("10-Fold LORO AUROC")
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.grid(True, axis="x", linestyle="-", linewidth=0.5, color=GRID_GRAY)
    add_panel_label(ax1, "(a)", x=-0.04, y=1.03)

    # Panel (b)
    y_b = list(range(len(ablations_b)))
    for y, (name, val, val_str) in zip(y_b, ablations_b):
        ax2.plot([0.50, val], [y, y], color=LIGHT_GRAY, linewidth=0.9, zorder=1)
        is_full = name == "Full 15 Features"
        ax2.scatter(
            val,
            y,
            color=BLACK,
            facecolor=BLACK if is_full else WHITE,
            edgecolor=BLACK,
            linewidth=1.0,
            s=28 if is_full else 24,
            zorder=3,
        )
        ax2.annotate(
            val_str,
            xy=(val, y),
            xytext=(-6, 0),
            textcoords="offset points",
            fontsize=7.3,
            ha="right",
            va="center",
            color=BLACK,
            bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.6),
        )

    ax2.axvline(full15_1s_val, color=DARK_GRAY, linestyle="--", linewidth=1.0, zorder=2)
    ax2.text(
        full15_1s_val + 0.003,
        0.05,
        f"Full 15 ({full15_1s_str})",
        fontsize=7.2,
        color=DARK_GRAY,
        ha="left",
        va="bottom",
        rotation=90,
    )
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([a[0] for a in ablations_b])
    ax2.set_xlim(0.50, 0.785)
    ax2.set_ylim(-0.6, len(ablations_b) - 0.4)
    ax2.set_xlabel("1-Seed LORO AUROC ($y_{\\mathrm{unverified}}$)")
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.grid(True, axis="x", linestyle="-", linewidth=0.5, color=GRID_GRAY)
    add_panel_label(ax2, "(b)", x=-0.04, y=1.03)

    return save_figure(fig, "fig5_model_ablations.pdf", preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build monochrome publication figures.")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to also write PNG previews for inspection.",
    )
    args = parser.parse_args()

    configure_matplotlib()
    outputs = [
        build_fig2(args.preview_dir),
        build_fig3(args.preview_dir),
        build_fig4(args.preview_dir),
        build_fig5(args.preview_dir),
    ]
    for path in outputs:
        print(f"Wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

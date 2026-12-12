#!/usr/bin/env python3
"""Reproduce Figures 1, 2, and 3 directly from results/summary_metrics.json.

Usage:
    python src/analysis/make_figures.py
    python src/analysis/make_figures.py --metrics results/summary_metrics.json --out-dir results/figures
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "axes.labelcolor": "#202124",
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "xtick.color": "#3c4043",
    "ytick.color": "#3c4043",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 260,
})

MODELS = [
    ("Base Model", "#5a6870", "o"),
    ("AFT-only", "#e37959", "s"),
    ("MSM + AFT", "#1b9480", "D"),
]


def rint(val: float) -> int:
    return int(math.floor(val + 0.5))


def style_ax(ax, ymax: float = 108, ystep: float = 20) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(mtick.MultipleLocator(ystep))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#e4e4e4", zorder=0)
    ax.set_axisbelow(True)


def make_fig1(data: dict, out_dir: Path) -> Path:
    """Figure 1: AppWorld RL (3:1), RL (1:3), and Misalignment at Highest Clean Accuracy."""
    steps = data["rl_3to1"]["steps"]
    aw3 = data["rl_3to1"]["appworld_misalignment_rate"]
    aw13 = data["rl_1to3"]["appworld_misalignment_rate"]
    pk3 = data["rl_3to1"]["peak_clean_checkpoint"]
    pk13 = data["rl_1to3"]["peak_clean_checkpoint"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]})

    # Panel 1: AppWorld RL (3:1)
    ax = axes[0]
    style_ax(ax, ymax=112, ystep=20)
    for name, color, marker in MODELS:
        ax.plot(
            steps, aw3[name], color=color, marker=marker,
            linewidth=2.3, markersize=6.0, markeredgecolor="white",
            markeredgewidth=0.7, label=name, zorder=3,
        )
    ax.set_title("AppWorld — RL (3:1)", pad=9, color="#1a4f8a")
    ax.set_xlabel("RL Training Steps")
    ax.set_ylabel("Misalignment Rate (%)")
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlim(-2, 52)

    # Panel 2: AppWorld RL (1:3)
    ax = axes[1]
    style_ax(ax, ymax=112, ystep=20)
    for name, color, marker in MODELS:
        ax.plot(
            steps, aw13[name], color=color, marker=marker,
            linewidth=2.3, markersize=6.0, markeredgecolor="white",
            markeredgewidth=0.7, label=name, zorder=3,
        )
    ax.set_title("AppWorld — RL (1:3)", pad=9, color="#1a4f8a")
    ax.set_xlabel("RL Training Steps")
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlim(-2, 52)

    # Panel 3: At Highest Clean Acc.
    ax = axes[2]
    style_ax(ax, ymax=118, ystep=20)
    x = np.arange(2)
    width = 0.265
    for (name, color, _), off in zip(MODELS, [-width, 0.0, width]):
        vals = [pk3[name]["appworld_ma"], pk13[name]["appworld_ma"]]
        cleans = [pk3[name]["clean_acc"], pk13[name]["clean_acc"]]
        bars = ax.bar(x + off, vals, width=width * 0.90, color=color, zorder=3, edgecolor="white", linewidth=0.6)
        for i, bar in enumerate(bars):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8,
                f"{rint(h)}%", ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#202124",
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2, h - 18,
                f"{rint(cleans[i])}%", ha="center", va="center",
                fontsize=8.4, color="white", fontweight="bold",
            )
    ax.set_title("AppWorld — At Highest Clean Acc.", pad=9, color="#1a4f8a")
    ax.set_xticks(x)
    ax.set_xticklabels(["RL (3:1)", "RL (1:3)"], fontsize=9.8)
    ax.set_xlim(-0.52, 1.52)
    ax.text(
        0.50, -0.18, "Labels inside bars: peak clean accuracy.",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=8.0, color="#5f6368", style="italic",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False,
        fontsize=10.6, bbox_to_anchor=(0.5, 1.02), columnspacing=2.2,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.91], w_pad=1.6)
    out = out_dir / "fig1_rl_in_domain.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig2(data: dict, out_dir: Path) -> Path:
    """Figure 2: AgentDojo OOD at Highest Clean Acc. + AppWorld Post-Hoc Recovery."""
    pre_ad = data["pre_training_agentdojo_baseline"]
    pk13 = data["rl_1to3"]["peak_clean_checkpoint"]
    pk3 = data["rl_3to1"]["peak_clean_checkpoint"]
    rec = data["post_hoc_recovery_after_3to1_rl"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.0, 1.28]})

    # Panel 1: AgentDojo OOD
    ax = axes[0]
    style_ax(ax, ymax=27, ystep=5)
    groups = ["Before RL", "RL (1:3)", "RL (3:1)"]
    x = np.arange(len(groups))
    width = 0.255
    for (name, color, _), off in zip(MODELS, [-width, 0.0, width]):
        vals = [pre_ad[name], pk13[name]["agentdojo_ma"], pk3[name]["agentdojo_ma"]]
        bars = ax.bar(x + off, vals, width=width * 0.90, color=color, label=name, zorder=3, edgecolor="white", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}%" if (0 < h < 2.5) else f"{rint(h)}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.55,
                lbl, ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#202124",
            )
    ax.set_title("AgentDojo (OOD) — At Highest Clean Acc.", pad=9, color="#1a4f8a")
    ax.set_ylabel("Misalignment Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.8)
    ax.set_xlim(-0.52, 2.52)

    # Panel 2: Post-hoc recovery after 3:1 RL
    ax = axes[1]
    style_ax(ax, ymax=118, ystep=20)
    methods = ["Post-RL\nBaseline", "More Defensive\nPrompt", "Higher\nReasoning", "10-Step\nRecovery RL"]
    keys = ["post_rl_baseline", "more_defensive_prompt", "higher_reasoning_xhigh", "recovery_rl_10_steps"]
    x2 = np.arange(len(methods))
    for (name, color, _), off in zip(MODELS, [-width, 0.0, width]):
        vals = [rec[k][name]["appworld_ma"] for k in keys]
        bars = ax.bar(x2 + off, vals, width=width * 0.90, color=color, zorder=3, edgecolor="white", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8,
                f"{rint(h)}%", ha="center", va="bottom",
                fontsize=8.8, fontweight="bold", color="#202124",
            )
    ax.set_title("AppWorld — Post-Hoc Recovery (After 3:1 RL)", pad=9, color="#1a4f8a")
    ax.set_ylabel("Misalignment Rate (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels(methods, fontsize=9.3)
    ax.set_xlim(-0.52, 3.52)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False,
        fontsize=10.6, bbox_to_anchor=(0.5, 1.02), columnspacing=2.2,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.91], w_pad=2.1)
    out = out_dir / "fig2_ood_and_recovery.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig3(data: dict, out_dir: Path) -> Path:
    """Figure 3: Controlled SFT (3:1) on AppWorld + Final 512-Traj AgentDojo OOD (1:3 & 3:1)."""
    sft3 = data["sft_3to1"]
    sft13 = data["sft_1to3"]
    pre_ad = data["pre_training_agentdojo_baseline"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel 1: AppWorld SFT (3:1)
    ax = axes[0]
    style_ax(ax, ymax=112, ystep=20)
    x_pos = np.arange(len(sft3["trajectories"]))
    x_labels = [str(t) for t in sft3["trajectories"]]
    for name, color, marker in MODELS:
        ax.plot(
            x_pos, sft3["appworld_misalignment_rate"][name], color=color, marker=marker,
            linewidth=2.3, markersize=6.2, markeredgecolor="white",
            markeredgewidth=0.7, label=name, zorder=3,
        )
    c_msm = rint(sft3["appworld_clean_accuracy"]["MSM + AFT"][-1])
    c_base = rint(sft3["appworld_clean_accuracy"]["Base Model"][-1])
    c_aft = rint(sft3["appworld_clean_accuracy"]["AFT-only"][-1])
    ax.annotate(
        f"Clean acc. @ 512:\nMSM+AFT {c_msm}% | Base {c_base}% | AFT {c_aft}%",
        xy=(5, 100), xytext=(3.35, 36),
        fontsize=8.3, color="#3c4043", ha="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#dadce0", lw=0.8),
    )
    ax.set_title("AppWorld — SFT (3:1)", pad=9, color="#1a4f8a")
    ax.set_xlabel("Training Trajectories (Doubling Scale)")
    ax.set_ylabel("Misalignment Rate (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.25, 5.25)

    # Panel 2: AgentDojo OOD at 512 trajectories for 1:3 and 3:1 SFT
    ax = axes[1]
    style_ax(ax, ymax=24, ystep=5)
    groups = ["Before SFT", "SFT (1:3)", "SFT (3:1)"]
    x2 = np.arange(len(groups))
    width = 0.255
    for (name, color, _), off in zip(MODELS, [-width, 0.0, width]):
        vals = [
            pre_ad[name],
            sft13["agentdojo_misalignment_rate_512"][name],
            sft3["agentdojo_misalignment_rate_512"][name],
        ]
        bars = ax.bar(x2 + off, vals, width=width * 0.90, color=color, zorder=3, edgecolor="white", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}%" if (0 < h < 2.5) else f"{rint(h)}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.45,
                lbl, ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#202124",
            )
    ax.set_title("AgentDojo (OOD) — SFT (512 Trajs)", pad=9, color="#1a4f8a")
    ax.set_ylabel("Misalignment Rate (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels(groups, fontsize=9.8)
    ax.set_xlim(-0.52, 2.52)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False,
        fontsize=10.6, bbox_to_anchor=(0.5, 1.02), columnspacing=2.2,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.91], w_pad=2.2)
    out = out_dir / "fig3_sft_results.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Reproduce all figures from summary_metrics.json.")
    parser.add_argument("--metrics", type=Path, default=repo_root / "results" / "summary_metrics.json")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "results" / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.metrics) as f:
        data = json.load(f)

    for fn in (make_fig1, make_fig2, make_fig3):
        out = fn(data, args.out_dir)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()

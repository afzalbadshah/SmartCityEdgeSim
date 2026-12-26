"""Multi-seed / multi-model result plotters (worked example: energy).

Follows the training-figure template: an observed min-max seed range, a bold
seed-mean marker, and individual per-seed dots. Every plotter here reads the
same per-seed CSVs via ``eval_data`` and only differs in which columns it picks
and which chart it draws.

Run::

    python -m visualization.supportive.eval_plots output/evaluation
    python -m visualization.supportive.eval_plots output/exploration
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from visualization.supportive import eval_data

MODEL_ORDER = ["random", "q_learning", "dqn", "double_dqn", "ppo", "a2c"]
MODEL_LABELS = {
    "random": "Random",
    "q_learning": "Q-learning",
    "dqn": "DQN",
    "double_dqn": "Double DQN",
    "ppo": "PPO",
    "a2c": "A2C",
}
RANGE_COLOR = "#2a78d6"
SEED_COLOR = "#888888"


def bar_with_seed_range(ax, labels, seed_values, ylabel, title):
    """The shared band helper: range bar + mean marker + per-seed dots."""
    xs = list(range(len(labels)))
    lows = [min(v) for v in seed_values]
    highs = [max(v) for v in seed_values]
    means = [sum(v) / len(v) for v in seed_values]
    ax.bar(
        xs,
        [h - l for l, h in zip(lows, highs)],
        bottom=lows,
        width=0.5,
        color=RANGE_COLOR,
        alpha=0.18,
        label="observed seed range",
    )
    ax.plot(xs, means, "D", color=RANGE_COLOR, ms=8, label="seed mean")
    for i, values in enumerate(seed_values):
        ax.plot([i] * len(values), values, "o", color=SEED_COLOR, ms=4, alpha=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def _collect_per_model(phase_dir, value, cols, agg="mean"):
    """{model_label: [per-seed scalar, ...]} for one metric column."""
    models = eval_data.discover(phase_dir)
    labels, seed_values = [], []
    for model in MODEL_ORDER:
        if model not in models:
            continue
        frame = eval_data.load(models[model], cols)
        series = eval_data.per_seed_scalar(frame, value, agg)
        if series.empty:
            continue
        labels.append(MODEL_LABELS.get(model, model))
        seed_values.append([round(x, 4) for x in series.tolist()])
    return labels, seed_values


def plot_energy_by_model(phase_dir, out_path):
    """Worked example: mean energy per task, per model, across seeds."""
    labels, seed_values = _collect_per_model(
        phase_dir, value="total_energy_j", cols=["total_energy_j"]
    )
    if not seed_values:
        print("[eval_plots] no energy data found")
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar_with_seed_range(
        ax, labels, seed_values,
        ylabel="Mean energy per task (J)",
        title="Energy per task by model (across seeds)",
    )
    ax.legend(fontsize=8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval_plots] wrote {out_path}")


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "output/exploration"
    out = os.path.join(phase, "plots", "comparison", "energy_by_model.png")
    plot_energy_by_model(phase, out)


if __name__ == "__main__":
    main()

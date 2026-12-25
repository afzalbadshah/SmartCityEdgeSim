import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

from plot_config import (
    ACTIVE_MODELS,
    COLORS_MODELS,
    MODEL_ALIASES,
    FIGURE_SIZE_SQUARE,
    FIGURE_DPI,
    FONTSIZE_TITLE,
    FONTSIZE_AXIS_LABEL,
    FONTSIZE_LEGEND,
    GRID_ALPHA,
    GRID_LINESTYLE,
    GRID_LINEWIDTH,
    LEGEND_FRAMEALPHA,
    LEGEND_NCOL,
    SERVICE_CLASSES,
)

BASE_PATH = Path("output/exploration/offloading")
OUTPUT_DIR = Path("visualization/training_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = list(ACTIVE_MODELS)
DETAILED_PLOT_MODELS = ["dqn", "double_dqn", "a2c"]
ACTION_COLUMNS = ["LOCAL_DEVICE", "MEC", "MEC_COLLAB", "METRO", "CLOUD", "UAV_BS"]
ACTION_LABELS = {
    "LOCAL_DEVICE": "Local Device",
    "MEC": "MEC",
    "MEC_COLLAB": "MEC Collaboration",
    "METRO": "Metro",
    "CLOUD": "Cloud",
    "UAV_BS": "UAV-BS",
}
TRAINING_LINE_COLOR = "#1f77b4"
TRAINING_ACTION_COLORS = {
    "LOCAL_DEVICE": "#1f77b4",
    "MEC": "#ff7f0e",
    "MEC_COLLAB": "#9467bd",
    "METRO": "#8c564b",
    "CLOUD": "#2ca02c",
    "UAV_BS": "#d62728",
}
TRAINING_PRIORITY_COLORS = {
    "URLLC": "#1f77b4",
    "mMTC": "#ff7f0e",
    "eMBB": "#2ca02c",
}
ACTION_ID_LABELS = {
    0: "LOCAL_DEVICE",
    1: "MEC",
    2: "MEC_COLLAB",
    3: "METRO",
    4: "CLOUD",
    5: "UAV_BS",
}
ACTION_ALIASES = {
    "LOCAL": "LOCAL_DEVICE",
    "LOCAL_DEVICE": "LOCAL_DEVICE",
    "DEVICE": "LOCAL_DEVICE",
    "MEC": "MEC",
    "BS": "MEC",
    "MEC_COLLAB": "MEC_COLLAB",
    "COLLAB": "MEC_COLLAB",
    "METRO": "METRO",
    "ME": "METRO",
    "CLOUD": "CLOUD",
    "CC": "CLOUD",
    "UAV": "UAV_BS",
    "UAV_BS": "UAV_BS",
    "UAVBS": "UAV_BS",
    "AIR": "UAV_BS",
}
PRIORITY_ORDER = list(SERVICE_CLASSES)
PRIORITY_FILENAME_LABELS = {
    "URLLC": "URLLC",
    "mMTC": "MMTC",
    "eMBB": "EMBB",
}
LINESTYLES = {
    "dqn": "-",
    "double_dqn": "--",
    "ppo": "-.",
    "a2c": ":",
    "q_learning": "-",
    "random": "--",
}
OUTPUT_FILES = [
    "training_epsilon_decay_comparison.png",
    "training_mean_reward_comparison.png",
    "training_action_share_LOCAL_DEVICE.png",
    "training_action_share_MEC.png",
    "training_action_share_MEC_COLLAB.png",
    "training_action_share_METRO.png",
    "training_action_share_CLOUD.png",
    "training_action_share_UAV_BS.png",
    "training_action_distribution_URLLC.png",
    "training_action_distribution_MMTC.png",
    "training_action_distribution_EMBB.png",
]


def clean_output_dir():
    for path in OUTPUT_DIR.iterdir():
        if path.is_file() and path.name.startswith("training_"):
            path.unlink(missing_ok=True)


def read_csv_if_exists(path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, engine="python")
    except Exception as exc:
        print(f"  [FAIL] {path.name}: {str(exc)[:80]}")
        return None

def normalize_priority(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    low = text.lower()
    if low in {"1", "1.0", "urllc", "urlc", "ultra_reliable_low_latency"}:
        return "URLLC"
    if low in {"2", "2.0", "mmtc", "massive_machine_type"}:
        return "mMTC"
    if low in {"3", "3.0", "embb", "enhanced_mobile_broadband"}:
        return "eMBB"
    if "urllc" in low or "urlc" in low:
        return "URLLC"
    if "mmtc" in low:
        return "mMTC"
    if "embb" in low:
        return "eMBB"
    return text


def normalize_action(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    try:
        numeric = int(float(text))
    except ValueError:
        numeric = None
    if numeric in ACTION_ID_LABELS:
        return ACTION_ID_LABELS[numeric]
    key = text.upper().replace(" ", "_").replace("-", "_")
    return ACTION_ALIASES.get(key, key)


def normalize_action_distribution(actions):
    if actions is None:
        return None
    actions = actions.copy()
    if "priority_class" in actions.columns:
        actions["priority_class"] = actions["priority_class"].map(normalize_priority)
    elif "priority" in actions.columns:
        actions["priority_class"] = actions["priority"].map(normalize_priority)

    raw_action_col = "action" if "action" in actions.columns else None
    if raw_action_col and not any(col in actions.columns for col in ACTION_COLUMNS):
        actions["action_label"] = actions[raw_action_col].map(normalize_action)
        actions = actions[actions["action_label"].isin(ACTION_COLUMNS)].copy()
        group_cols = ["round"]
        if "priority_class" in actions.columns:
            group_cols.append("priority_class")
        counts = (
            actions.groupby(group_cols + ["action_label"], observed=True)
            .size()
            .unstack("action_label", fill_value=0)
            .reindex(columns=ACTION_COLUMNS, fill_value=0)
        )
        totals = counts.sum(axis=1).replace(0, pd.NA)
        return counts.div(totals, axis=0).fillna(0.0).reset_index()

    for col in ACTION_COLUMNS:
        if col in actions.columns:
            actions[col] = pd.to_numeric(actions[col], errors="coerce")
    return actions

def load_training_data():
    data = {}
    for model in MODELS:
        model_dir = BASE_PATH / model
        reward = read_csv_if_exists(model_dir / f"{model}_reward_log.csv")
        epsilon = read_csv_if_exists(model_dir / f"{model}_epsilon_decay.csv")
        actions = read_csv_if_exists(model_dir / f"{model}_action_distribution.csv")

        if reward is None and epsilon is None and actions is None:
            print(f"  [SKIP] {model}: no exploration training CSVs found")
            continue

        for df in (reward, epsilon, actions):
            if df is not None and "round" in df.columns:
                df["round"] = pd.to_numeric(df["round"], errors="coerce")
        if reward is not None and "reward" in reward.columns:
            reward["reward"] = pd.to_numeric(reward["reward"], errors="coerce")
            if "priority_class" in reward.columns:
                reward["priority_class"] = reward["priority_class"].map(normalize_priority)
            elif "priority" in reward.columns:
                reward["priority_class"] = reward["priority"].map(normalize_priority)
        if epsilon is not None and "epsilon" in epsilon.columns:
            epsilon["epsilon"] = pd.to_numeric(epsilon["epsilon"], errors="coerce")
        actions = normalize_action_distribution(actions)

        data[model] = {"reward": reward, "epsilon": epsilon, "actions": actions}
        print(
            f"  [OK] {model}: "
            f"reward={0 if reward is None else len(reward):,}, "
            f"epsilon={0 if epsilon is None else len(epsilon):,}, "
            f"actions={0 if actions is None else len(actions):,}"
        )
    return data


def by_round_mean(df, value_col, smooth_window=1):
    clean = df.dropna(subset=["round", value_col]).copy()
    if clean.empty:
        return clean
    grouped = clean.groupby("round", as_index=False)[value_col].mean().sort_values("round")
    if smooth_window and smooth_window > 1:
        grouped[value_col] = grouped[value_col].rolling(smooth_window, min_periods=1).mean()
    return grouped


def reward_by_round_stats(df, smooth_window=75):
    """Return smooth per-round reward mean and within-round interquartile band."""
    clean = df.dropna(subset=["round", "reward"])[["round", "reward"]].copy()
    if clean.empty:
        return clean
    grouped = clean.groupby("round")["reward"]
    stats = grouped.agg(
        mean_reward="mean",
        p25_reward=lambda values: values.quantile(0.25),
        p75_reward=lambda values: values.quantile(0.75),
    ).reset_index().sort_values("round")
    for column in ("mean_reward", "p25_reward", "p75_reward"):
        stats[column] = stats[column].rolling(
            smooth_window,
            min_periods=1,
        ).mean()
    return stats


def style_axis(ax, ylabel):
    ax.set_xlabel("Round", fontsize=FONTSIZE_AXIS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONTSIZE_AXIS_LABEL)
    ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_model_lines(data, key, value_col, ylabel, title, filename, smooth_window=1):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
    plotted = False
    for model in MODELS:
        df = data.get(model, {}).get(key)
        if df is None or value_col not in df.columns:
            continue
        series = by_round_mean(df, value_col, smooth_window=smooth_window)
        if series.empty:
            continue
        ax.plot(
            series["round"],
            series[value_col],
            label=MODEL_ALIASES.get(model, model),
            color=COLORS_MODELS[model],
            linewidth=2.2,
            linestyle=LINESTYLES.get(model, "-"),
            alpha=0.9,
        )
        plotted = True
    if plotted:
        style_axis(ax, ylabel)
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  [DONE] {filename}")
    plt.close(fig)


def plot_mean_reward_comparison(data, smooth_window=75):
    """Compare smooth reward means with within-round task-variation bands."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
    plotted = False
    for model in MODELS:
        reward = data.get(model, {}).get("reward")
        if reward is None or "reward" not in reward.columns:
            continue
        series = reward_by_round_stats(reward, smooth_window=smooth_window)
        if series.empty:
            continue
        ax.fill_between(
            series["round"],
            series["p25_reward"],
            series["p75_reward"],
            color=COLORS_MODELS[model],
            alpha=0.07,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            series["round"],
            series["mean_reward"],
            label=MODEL_ALIASES.get(model, model),
            color=COLORS_MODELS[model],
            linewidth=2.2,
            linestyle="-",
            alpha=0.92,
            zorder=3,
        )
        plotted = True

    if plotted:
        style_axis(ax, f"Mean Reward ({smooth_window}-round rolling mean)")
        ax.legend(
            loc="upper left",
            fontsize=FONTSIZE_LEGEND,
            framealpha=LEGEND_FRAMEALPHA,
            ncol=LEGEND_NCOL,
        )
        ax.text(
            0.99,
            0.02,
            "Shading: rolling P25-P75 task reward",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=max(7, FONTSIZE_LEGEND - 1),
            color="#555555",
        )
        save_training_figure(fig, "training_mean_reward_comparison.png")
    else:
        plt.close(fig)



def save_training_figure(fig, filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  [DONE] {filename}")
    plt.close(fig)


def plot_individual_training_plots(data, model):
    model_data = data.get(model, {})
    reward = model_data.get("reward")
    epsilon = model_data.get("epsilon")
    actions = model_data.get("actions")
    file_label = "ddqn" if model == "double_dqn" else model

    if reward is not None and "reward" in reward.columns:
        series = by_round_mean(reward, "reward", smooth_window=1)
        if not series.empty:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
            ax.plot(
                series["round"],
                series["reward"],
                color=TRAINING_LINE_COLOR,
                linewidth=1.1,
                marker=".",
                markersize=2.4,
                alpha=0.85,
            )
            style_axis(ax, "Average Reward")
            save_training_figure(fig, f"training_{file_label}_average_reward.png")

    if epsilon is not None and "epsilon" in epsilon.columns:
        series = by_round_mean(epsilon, "epsilon", smooth_window=1)
        if not series.empty:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
            ax.plot(
                series["round"],
                series["epsilon"],
                color=TRAINING_LINE_COLOR,
                linewidth=1.2,
                alpha=0.9,
            )
            ax.set_ylim(-0.03, max(1.0, float(series["epsilon"].max()) * 1.03))
            style_axis(ax, "Epsilon")
            save_training_figure(fig, f"training_{file_label}_epsilon_decay.png")

    if actions is not None and any(action in actions.columns for action in ACTION_COLUMNS):
        action_data = actions.copy()
        if "priority_class" in action_data.columns and (action_data["priority_class"].astype(str) == "ALL").any():
            action_data = action_data[action_data["priority_class"].astype(str) == "ALL"]
        action_data = action_data.dropna(subset=["round"]).sort_values("round")
        present_actions = []
        for action in ACTION_COLUMNS:
            if action not in action_data.columns:
                continue
            action_data[action] = pd.to_numeric(action_data[action], errors="coerce").fillna(0.0)
            if action_data[action].sum() > 0:
                present_actions.append(action)
        if not action_data.empty and present_actions:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
            bottom = pd.Series(0.0, index=action_data.index)
            for action in present_actions:
                ax.bar(
                    action_data["round"],
                    action_data[action],
                    bottom=bottom,
                    width=1.0,
                    label=ACTION_LABELS.get(action, action),
                    color=TRAINING_ACTION_COLORS.get(action),
                    alpha=0.88,
                    linewidth=0,
                )
                bottom = bottom + action_data[action]
            ax.set_ylim(0, 1.0)
            style_axis(ax, "Action Ratio")
            ax.legend(fontsize=max(7, FONTSIZE_LEGEND - 1), framealpha=LEGEND_FRAMEALPHA, loc="lower right")
            save_training_figure(fig, f"training_{file_label}_action_distribution.png")

    if reward is not None and "reward" in reward.columns and "priority_class" in reward.columns:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
        plotted = False
        for priority in PRIORITY_ORDER:
            subset = reward[reward["priority_class"].astype(str) == priority]
            if subset.empty:
                continue
            series = by_round_mean(subset, "reward", smooth_window=1)
            if series.empty:
                continue
            ax.plot(
                series["round"],
                series["reward"],
                linewidth=1.0,
                label=priority,
                color=TRAINING_PRIORITY_COLORS.get(priority),
                alpha=0.85,
            )
            plotted = True
        if plotted:
            style_axis(ax, "Reward")
            ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, loc="lower right")
            save_training_figure(fig, f"training_{file_label}_priority_reward.png")
        else:
            plt.close(fig)

def plot_action_share(data, action):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
    plotted = False
    y_max_seen = 0.0
    for model in MODELS:
        df = data.get(model, {}).get("actions")
        if df is None or action not in df.columns:
            continue
        if "priority_class" in df.columns and (df["priority_class"].astype(str) == "ALL").any():
            df = df[df["priority_class"].astype(str) == "ALL"]
        series = by_round_mean(df, action, smooth_window=1)
        if series.empty:
            continue
        y_values = series[action] * 100.0
        y_max_seen = max(y_max_seen, float(y_values.max()))
        ax.plot(
            series["round"],
            y_values,
            label=MODEL_ALIASES.get(model, model),
            color=COLORS_MODELS[model],
            linewidth=2.0,
            linestyle=LINESTYLES.get(model, "-"),
            alpha=0.9,
        )
        plotted = True
    if plotted:
        style_axis(ax, "% of Decisions")
        if y_max_seen <= 20.0:
            upper = max(5.0, min(20.0, y_max_seen * 1.25))
            ax.set_ylim(-0.5, upper)
        else:
            ax.set_ylim(-2, 102)
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
        plt.tight_layout()
        filename = f"training_action_share_{action}.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  [DONE] {filename}")
    plt.close(fig)

def plot_action_distribution_by_priority(data, priority):
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.2), dpi=FIGURE_DPI)
    axes = axes.ravel()
    plotted_any = False

    for ax, action in zip(axes, ACTION_COLUMNS):
        plotted = False
        y_max_seen = 0.0
        for model in MODELS:
            df = data.get(model, {}).get("actions")
            if df is None or action not in df.columns or "priority_class" not in df.columns:
                continue
            subset = df[df["priority_class"].astype(str) == priority]
            if subset.empty:
                continue
            series = by_round_mean(subset, action, smooth_window=1)
            if series.empty:
                continue
            y_values = series[action] * 100.0
            y_max_seen = max(y_max_seen, float(y_values.max()))
            ax.plot(
                series["round"],
                y_values,
                label=MODEL_ALIASES.get(model, model),
                color=COLORS_MODELS[model],
                linewidth=1.8,
                linestyle=LINESTYLES.get(model, "-"),
                alpha=0.9,
            )
            plotted = True
            plotted_any = True

        style_axis(ax, "% of Decisions")
        ax.set_title(ACTION_LABELS.get(action, action), fontsize=FONTSIZE_TITLE)
        if plotted:
            if y_max_seen <= 20.0:
                upper = max(5.0, min(20.0, y_max_seen * 1.25))
                ax.set_ylim(-0.5, upper)
            else:
                ax.set_ylim(-2, 102)
        else:
            ax.text(0.5, 0.5, "No priority data", ha="center", va="center", transform=ax.transAxes)
            ax.set_ylim(0, 1)

    if plotted_any:
        handles, labels = axes[0].get_legend_handles_labels()
        if not handles:
            for ax in axes[1:]:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    break
        fig.legend(
            handles,
            labels,
            fontsize=FONTSIZE_LEGEND,
            framealpha=LEGEND_FRAMEALPHA,
            ncol=LEGEND_NCOL,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
        )
        plt.tight_layout(rect=(0, 0, 1, 0.95))
        filename = f"training_action_distribution_{PRIORITY_FILENAME_LABELS.get(priority, priority)}.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  [DONE] {filename}")
    plt.close(fig)

def main():
    print("TRAINING COMPARISON PLOTTER - EXPLORATION FILES")
    data = load_training_data()
    if not data:
        print("No exploration training data found.")
        return
    clean_output_dir()
    plot_model_lines(
        data,
        key="epsilon",
        value_col="epsilon",
        ylabel="Epsilon",
        title="Epsilon Decay by Round",
        filename="training_epsilon_decay_comparison.png",
        smooth_window=1,
    )
    plot_mean_reward_comparison(data, smooth_window=75)
    for model in DETAILED_PLOT_MODELS:
        plot_individual_training_plots(data, model)
    for action in ACTION_COLUMNS:
        plot_action_share(data, action)
    for priority in PRIORITY_ORDER:
        plot_action_distribution_by_priority(data, priority)
    generated_count = len(list(OUTPUT_DIR.glob("training_*.png")))
    print(f"Generated {generated_count} plots in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from plot_config import (
    ACTIVE_MODELS,
    load_model_seeds,
    RESULTS_PHASE,
    COLORS_MODELS,
    FIGURE_DPI,
    FIGURE_SIZE_SQUARE,
    FONTSIZE_AXIS_LABEL,
    FONTSIZE_LEGEND,
    GRID_ALPHA,
    GRID_LINESTYLE,
    GRID_LINEWIDTH,
    LEGEND_FRAMEALPHA,
    LEGEND_NCOL,
    MODEL_ALIASES,
    SERVICE_CLASSES,
    SHADING_ALPHA,
)

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    plt.style.use("default")

BASE_PATH = Path("output/evaluation/offloading")
OUTPUT_DIR = Path("visualization/cost_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["dqn", "double_dqn", "ppo", "a2c", "q_learning", "random"]
for _model, _color in {
    "dqn": "#e41a1c",
    "double_dqn": "#2ca02c",
    "ppo": "#1f77b4",
    "a2c": "#ff7f0e",
    "q_learning": "#9467bd",
    "random": "#111111",
}.items():
    COLORS_MODELS.setdefault(_model, _color)
for _model, _label in {
    "dqn": "DQN",
    "double_dqn": "Double DQN",
    "ppo": "PPO",
    "a2c": "A2C",
    "q_learning": "Q-Learning",
    "random": "Random",
}.items():
    MODEL_ALIASES.setdefault(_model, _label)
COST_COMPONENTS = [
    "tx_cost",
    "proc_cost",
    "cooling_cost",
    "operation_energy_cost",
    "propulsion_cost",
    "device_wait_cost",
    "device_battery_cost",
]
COST_COLUMNS = ["cost", *COST_COMPONENTS]
COMPONENT_LABELS = {
    "tx_cost": "TX",
    "proc_cost": "Processing",
    "cooling_cost": "Cooling",
    "operation_energy_cost": "Operation Energy",
    "propulsion_cost": "Propulsion",
    "device_wait_cost": "Device Wait",
    "device_battery_cost": "Device Battery",
}
COMPONENT_COLORS = {
    "tx_cost": "#4477aa",
    "proc_cost": "#66ccee",
    "cooling_cost": "#228833",
    "operation_energy_cost": "#ccbb44",
    "propulsion_cost": "#ee6677",
    "device_wait_cost": "#aa3377",
    "device_battery_cost": "#bbbbbb",
}
TIER_ORDER = ["LOCAL_DEVICE", "MEC", "UAV_BS", "CLOUD", "METRO", "MEC_COLLAB"]


def normalize_tier(value):
    if pd.isna(value):
        return "UNKNOWN"
    text = str(value).strip().upper()
    aliases = {
        "LOCAL": "LOCAL_DEVICE",
        "LOCAL DEVICE": "LOCAL_DEVICE",
        "UAV": "UAV_BS",
        "UAV-BS": "UAV_BS",
    }
    return aliases.get(text, text)


def load_model_data():
    all_data = {}
    print(f"  phase: {RESULTS_PHASE} (set SMARTCITY_PLOT_PHASE to change)")
    for model in MODELS:
        try:
            df = load_model_seeds(model)   # all seeds, tagged with `seed`
        except Exception as exc:
            print(f"  [FAIL] {model}: {str(exc)[:80]}")
            continue
        if df is None or df.empty:
            print(f"  [SKIP] {model}: no data found")
            continue

        df["model"] = model
        df["round"] = pd.to_numeric(df.get("round"), errors="coerce")
        if "processing_tier" not in df.columns and "selected_tier" in df.columns:
            df["processing_tier"] = df["selected_tier"]
        df["processing_tier"] = df.get("processing_tier", "UNKNOWN").apply(normalize_tier)

        for col in COST_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        all_data[model] = df
        print(f"  [OK] {model}: {len(df):,} tasks")
    return all_data


def round_batches(df, value_col):
    clean = df.dropna(subset=["round", value_col]).copy()
    if clean.empty:
        return pd.DataFrame()
    clean["batch"] = ((clean["round"] - 1) // 50).astype(int)
    stats = clean.groupby("batch")[value_col].agg(["mean", "std", "count"])
    stats["round_axis"] = (stats.index.to_numpy() + 1) * 50
    return stats


def style_axis(ax, ylabel):
    ax.set_xlabel("Round", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_cost_trends(all_data):
    print("\n[1] Cost trends by service class")
    labels = {"cost": "Total Cost", **{c: COMPONENT_LABELS[c] + " Cost" for c in COST_COMPONENTS}}
    for col in COST_COLUMNS:
        for service_class in SERVICE_CLASSES:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
            plotted = False
            for model in MODELS:
                df = all_data.get(model)
                if df is None:
                    continue
                subset = df[df["service_class"] == service_class]
                stats = round_batches(subset, col)
                if stats.empty:
                    continue
                ax.plot(
                    stats["round_axis"],
                    stats["mean"],
                    marker="o",
                    label=f"{MODEL_ALIASES.get(model, model)} (n={int(stats['count'].iloc[0])})",
                    linewidth=2.2,
                    markersize=4.5,
                    color=COLORS_MODELS[model],
                    alpha=0.9,
                )
                ax.fill_between(
                    stats["round_axis"],
                    stats["mean"] - stats["std"].fillna(0),
                    stats["mean"] + stats["std"].fillna(0),
                    color=COLORS_MODELS[model],
                    alpha=SHADING_ALPHA,
                )
                plotted = True
            if plotted:
                style_axis(ax, labels[col])
                ax.legend(loc="best", fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
                plt.tight_layout()
                filename = f"{col}_{service_class}.png"
                plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
                print(f"  [DONE] {filename}")
            plt.close(fig)


def plot_stacked_by_service(all_data):
    print("\n[2] Stacked component cost by service class")
    combined = pd.concat(all_data.values(), ignore_index=True)
    for service_class in SERVICE_CLASSES:
        subset = combined[combined["service_class"] == service_class]
        if subset.empty:
            continue
        grouped = subset.groupby("model")[COST_COMPONENTS].mean().reindex([m for m in MODELS if m in all_data])
        fig, ax = plt.subplots(figsize=(12, 7), dpi=FIGURE_DPI)
        bottom = np.zeros(len(grouped))
        x = np.arange(len(grouped))
        for component in COST_COMPONENTS:
            values = grouped[component].to_numpy()
            ax.bar(x, values, bottom=bottom, label=COMPONENT_LABELS[component], color=COMPONENT_COLORS[component])
            bottom += values
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_ALIASES.get(m, m) for m in grouped.index], rotation=25, ha="right")
        ax.set_ylabel("Mean Cost per Task", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.set_title(f"Cost Component Breakdown - {service_class}", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.grid(True, axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=2)
        plt.tight_layout()
        filename = f"stacked_cost_components_{service_class}.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  [DONE] {filename}")
        plt.close(fig)


def plot_stacked_by_tier(all_data):
    print("\n[3] Stacked component cost by tier and service class")
    combined = pd.concat(all_data.values(), ignore_index=True)
    for service_class in SERVICE_CLASSES:
        subset = combined[combined["service_class"] == service_class]
        if subset.empty:
            continue
        grouped = subset.groupby("processing_tier")[COST_COMPONENTS].mean()
        tier_index = [t for t in TIER_ORDER if t in grouped.index] + [t for t in grouped.index if t not in TIER_ORDER]
        grouped = grouped.reindex(tier_index)
        fig, ax = plt.subplots(figsize=(12, 7), dpi=FIGURE_DPI)
        bottom = np.zeros(len(grouped))
        x = np.arange(len(grouped))
        for component in COST_COMPONENTS:
            values = grouped[component].to_numpy()
            ax.bar(x, values, bottom=bottom, label=COMPONENT_LABELS[component], color=COMPONENT_COLORS[component])
            bottom += values
        ax.set_xticks(x)
        ax.set_xticklabels(grouped.index, rotation=25, ha="right")
        ax.set_ylabel("Mean Cost per Task", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.set_title(f"Tier Cost Component Breakdown - {service_class}", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.grid(True, axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=2)
        plt.tight_layout()
        filename = f"tier_cost_components_{service_class}.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  [DONE] {filename}")
        plt.close(fig)


def plot_dqn_ddqn_focus(all_data):
    print("\n[4] DQN/DDQN focused component comparison")
    focus_models = [m for m in ["dqn", "double_dqn"] if m in all_data]
    if not focus_models:
        return
    combined = pd.concat([all_data[m] for m in focus_models], ignore_index=True)
    grouped = combined.groupby(["service_class", "model"])[COST_COMPONENTS].mean().reset_index()
    for service_class in SERVICE_CLASSES:
        subset = grouped[grouped["service_class"] == service_class].set_index("model")
        if subset.empty:
            continue
        subset = subset.reindex(focus_models)
        fig, ax = plt.subplots(figsize=(10, 6), dpi=FIGURE_DPI)
        bottom = np.zeros(len(subset))
        x = np.arange(len(subset))
        for component in COST_COMPONENTS:
            values = subset[component].to_numpy()
            ax.bar(x, values, bottom=bottom, label=COMPONENT_LABELS[component], color=COMPONENT_COLORS[component])
            bottom += values
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_ALIASES.get(m, m) for m in subset.index])
        ax.set_ylabel("Mean Cost per Task", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.set_title(f"DQN vs Double DQN Cost Breakdown - {service_class}", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.grid(True, axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=2)
        plt.tight_layout()
        filename = f"dqn_ddqn_cost_components_{service_class}.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  [DONE] {filename}")
        plt.close(fig)


def write_summary(all_data):
    print("\n[5] Summary tables")
    combined = pd.concat(all_data.values(), ignore_index=True)
    summary_cols = ["model", "service_class", "processing_tier", *COST_COLUMNS]
    summary = (
        combined.groupby(["model", "service_class", "processing_tier"])[COST_COLUMNS]
        .mean()
        .reset_index()
        .loc[:, summary_cols]
    )
    csv_path = OUTPUT_DIR / "cost_component_summary.csv"
    summary.to_csv(csv_path, index=False)

    txt_path = OUTPUT_DIR / "00_SUMMARY_STATISTICS.txt"
    with open(txt_path, "w") as f:
        f.write("COST COMPONENT SUMMARY\n")
        f.write("=" * 100 + "\n\n")
        for model in MODELS:
            if model not in all_data:
                continue
            df = all_data[model]
            f.write(f"MODEL: {model.upper()}\n")
            f.write("-" * 100 + "\n")
            for service_class in SERVICE_CLASSES:
                subset = df[df["service_class"] == service_class]
                if subset.empty:
                    continue
                f.write(f"  {service_class}: tasks={len(subset):,}, avg_total_cost={subset['cost'].mean():.6f}\n")
                for component in COST_COMPONENTS:
                    f.write(f"    {component}: {subset[component].mean():.9f}\n")
            f.write("\n")
    print(f"  [DONE] {csv_path}")
    print(f"  [DONE] {txt_path}")


def main():
    print("=" * 120)
    print("COST PLOTTER: Component-Level Cost Analysis")
    print("=" * 120)
    print("\nLoading model data...")
    all_data = load_model_data()
    if not all_data:
        print("No model data loaded. Exiting.")
        return
    plot_cost_trends(all_data)
    plot_stacked_by_service(all_data)
    plot_stacked_by_tier(all_data)
    plot_dqn_ddqn_focus(all_data)
    write_summary(all_data)
    print("\n" + "=" * 120)
    print(f"ALL COST PLOTS GENERATED IN: {OUTPUT_DIR}")
    print("=" * 120)


if __name__ == "__main__":
    main()

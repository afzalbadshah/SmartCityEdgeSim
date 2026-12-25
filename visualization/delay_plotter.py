import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Import shared configuration
from plot_config import (
    COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
    FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, GRID_ALPHA, GRID_LINEWIDTH, GRID_LINESTYLE,
    SHADING_ALPHA, SERVICE_CLASSES, LEGEND_NCOL, LEGEND_FRAMEALPHA,
    load_model_seeds, RESULTS_PHASE
)

warnings.filterwarnings("ignore")

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    plt.style.use("default")


base_path = Path("output/evaluation/offloading")
models = ACTIVE_MODELS
model_labels = MODEL_ALIASES
priority_order = SERVICE_CLASSES
output_dir = Path("visualization/delay_plots")
output_dir.mkdir(parents=True, exist_ok=True)
plot_output_dir = output_dir
shaded_output_dir = output_dir / "shaded"


# Line-clarity styling for overlapping model curves, shared with
# energy_plotter.py so related per-round figures use the same visual language:
# a distinct dash pattern + marker per model, marker positions
# staggered so coincident lines stay individually visible, hero models
# (DQN/Double DQN) thicker, drawn on top, with a white halo. Data values are
# never offset -- separation is purely visual styling.
MODEL_STYLES = {
    'dqn':        {'dashes': None,         'marker': 'o', 'lw': 3.0, 'ms': 7.5, 'zorder': 10, 'halo': True},
    'double_dqn': {'dashes': (5, 2.5),     'marker': 's', 'lw': 3.0, 'ms': 7.0, 'zorder': 11, 'halo': True},
    'a2c':        {'dashes': (1, 1.4),     'marker': 'D', 'lw': 2.0, 'ms': 5.5, 'zorder': 6,  'halo': False},
    'ppo':        {'dashes': (7, 2),       'marker': '^', 'lw': 2.0, 'ms': 6.0, 'zorder': 5,  'halo': False},
    'q_learning': {'dashes': (2, 2),       'marker': 'v', 'lw': 2.0, 'ms': 6.0, 'zorder': 4,  'halo': False},
    'random':     {'dashes': (4, 2, 1, 2), 'marker': 'X', 'lw': 1.7, 'ms': 5.5, 'zorder': 3,  'halo': False},
}
_MODEL_ORDER = list(MODEL_STYLES.keys())
_DEFAULT_STYLE = {'dashes': None, 'marker': 'o', 'lw': 2.0, 'ms': 5.0, 'zorder': 3, 'halo': False}


def model_style(model):
    return MODEL_STYLES.get(model, _DEFAULT_STYLE)


def model_markevery(model, n_points, n_markers=12):
    """Stagger marker positions per model so markers on coincident lines
    interleave instead of stacking on the same x positions."""
    if n_points <= n_markers:
        return None
    stride = max(2, n_points // n_markers)
    offset = _MODEL_ORDER.index(model) % stride if model in _MODEL_ORDER else 0
    return (offset, stride)


def apply_line_style(line, model):
    style = model_style(model)
    if style['dashes'] is not None:
        line.set_dashes(style['dashes'])
    if style['halo']:
        line.set_path_effects([pe.Stroke(linewidth=style['lw'] + 2.0, foreground='white'), pe.Normal()])


# Per-round delay metrics. Each tuple contains the data column, axis label, and
# clear filename prefix. Derived totals are always built in load_model_data();
# transmission and processing delays are plotted only when present in the CSV.
DELAY_TREND_METRICS = [
    ("total_e2e_delay_ms", "E2E Delay (ms)", "e2e_delay"),
    ("trans_delay_ms", "Transmission Delay (ms)", "transmission_delay"),
    ("total_propagation_delay_ms", "Propagation Delay (ms)", "propagation_delay"),
    ("processing_delay_ms", "Processing Delay (ms)", "processing_delay"),
]

SHADED_METRIC_SPECS = {
    "e2e": {
        "columns": ("total_e2e_delay_ms",),
        "label": "Complete E2E delay (ms)",
        "filename": "e2e_delay",
    },
    "transmission": {
        "columns": ("trans_delay_ms",),
        "label": "Transmission delay (ms)",
        "filename": "transmission_delay",
    },
    "propagation": {
        "columns": ("total_propagation_delay_ms",),
        "label": "Propagation delay (ms)",
        "filename": "propagation_delay",
    },
    "processing": {
        "columns": ("processing_delay_ms", "proc_delay_ms"),
        "label": "Processing delay (ms)",
        "filename": "processing_delay",
    },
}
SHADED_METRIC_ORDER = tuple(SHADED_METRIC_SPECS)
SHADED_MODEL_MARKERS = {
    "dqn": "o",
    "double_dqn": "s",
    "ppo": "^",
    "a2c": "D",
    "q_learning": "v",
    "random": "X",
}
SHADED_MODEL_LINESTYLES = {
    "dqn": "--",
    "double_dqn": "--",
    "ppo": "-.",
    "a2c": ":",
    "q_learning": (0, (3, 2)),
    "random": (0, (4, 2, 1, 2)),
}
SHADED_MODEL_MARK_EVERY = {
    "dqn": (0, 2),
    "double_dqn": (1, 2),
    "ppo": 1,
    "a2c": 1,
    "q_learning": 1,
    "random": 1,
}
SHADED_MODEL_ZORDER = {
    "dqn": 8,
    "double_dqn": 7,
    "a2c": 6,
    "ppo": 5,
    "q_learning": 4,
    "random": 3,
}

delay_cols_requested = [
    "deadline_delay_ms",
    "handover_delay_ms",
    "mobility_handover_delay_ms",
    "delay_regret_ms",
    "delay_ms",
    "tier_delay_ms",
    "tier_delay_constant_ms",
    "objective_delay_ms",
    "trans_delay_ms",
    "tx_delay_wireless_ms",
    "tx_delay_wired_ms",
    "propagation_wireless_ms",
    "propagation_wired_ms",
    "propagation_total_ms",
    "prop_onboard_ms",
    "estimated_waiting_time_ms",
    "queue_delay_ms",
    "waiting_time_ms",
    "service_time_ms",
    "proc_delay_ms",
    "processing_delay_ms",
    "handover_delay_component_ms",
    "e2e_delay_ms",
    "e2e_delay_incl_processing_ms",
    "e2e_delay_incl_tx_ms",
    "e2e_delay_no_processing_ms",
    "predicted_completion_time_no_proc_ms",
    "latency_ms",
    "complete_latency_ms",
]

# Delay component breakdown for stacked bar charts
# DEADLINE DELAY COMPONENTS: Wireless Prop + Wired Prop + Handover + Tier Constant
deadline_delay_component_cols = [
    ("propagation_wireless_ms", "Propagation (Wireless)"),
    ("propagation_wired_ms", "Propagation (Wired)"),
    ("handover_delay_ms", "Handover"),
    ("tier_delay_constant_ms", "Tier Constant"),
]

# E2E DELAY COMPONENTS: Wireless Prop + Wired Prop + Transmission + Queue + Processing
e2e_component_cols = [
    ("propagation_wireless_ms", "Propagation (Wireless)"),
    ("propagation_wired_ms", "Propagation (Wired)"),
    ("trans_delay_ms", "Transmission"),
    ("queue_delay_ms", "Queue"),
    ("processing_delay_ms", "Processing"),
]

e2e_cols = [
    ("objective_delay_ms", "Objective"),
    ("e2e_delay_no_processing_ms", "E2E no processing"),
    ("e2e_delay_incl_processing_ms", "E2E incl. processing"),
    ("e2e_delay_incl_tx_ms", "E2E incl. tx"),
    ("complete_latency_ms", "Complete latency"),
]


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create regular and shaded delay plots."
    )
    parser.add_argument(
        "--band",
        choices=("std", "iqr", "both"),
        default="both",
        help="Shaded-band definition: mean +/- SD, P25-P75, or both.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=SHADED_METRIC_ORDER,
        default=None,
        help="Optional shaded metric subset; defaults to all four metrics.",
    )
    parser.add_argument(
        "--bin-width",
        type=int,
        default=50,
        help="Connected-device bin width for shaded plots (default: 50).",
    )
    parser.add_argument(
        "--band-alpha",
        type=float,
        default=min(float(SHADING_ALPHA), 0.14),
        help="Shaded-band opacity (default capped at 0.14).",
    )
    args = parser.parse_args()
    if args.bin_width <= 0:
        parser.error("--bin-width must be positive")
    if not 0.0 < args.band_alpha <= 1.0:
        parser.error("--band-alpha must be in (0, 1]")
    return args


def load_model_data() -> tuple[dict[str, pd.DataFrame], list[str]]:
    all_models_data: dict[str, pd.DataFrame] = {}
    available_delay_cols: set[str] = set()

    print("=" * 100)
    print("DELAY PLOTTER: Delay Components, Percentiles, and Collective Summaries")
    print("=" * 100)
    print("\nLoading model data...")

    print(f"  phase: {RESULTS_PHASE} (set SMARTCITY_PLOT_PHASE to change)")
    for model in models:
        try:
            want = ["round", "active_devices_this_round", "priority_class", "class_name", "allocated_tier", "processing_tier", "deadline_ms", *delay_cols_requested]
            df = load_model_seeds(model, want)   # all seeds, tagged with `seed`
            if df is None or df.empty:
                print(f"  [SKIP] {model}: no data found")
                continue
            delay_cols = [c for c in delay_cols_requested if c in df.columns]
            if "priority_class" not in df.columns and "class_name" in df.columns:
                df["priority_class"] = df["class_name"]
            elif "priority_class" in df.columns and "class_name" in df.columns:
                df["priority_class"] = df["priority_class"].fillna(df["class_name"])

            df["round"] = pd.to_numeric(df["round"], errors="coerce")
            for col in delay_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            for col in ["active_devices_this_round", "deadline_ms"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            if "complete_latency_ms" in df.columns:
                df["total_e2e_delay_ms"] = df["complete_latency_ms"]
            elif "e2e_delay_incl_tx_ms" in df.columns:
                df["total_e2e_delay_ms"] = df["e2e_delay_incl_tx_ms"]
            elif "e2e_delay_ms" in df.columns:
                df["total_e2e_delay_ms"] = df["e2e_delay_ms"]
            else:
                df["total_e2e_delay_ms"] = np.nan

            if "processing_tier" not in df.columns and "allocated_tier" in df.columns:
                df["processing_tier"] = df["allocated_tier"]
            if "processing_tier" in df.columns:
                df["processing_tier"] = df["processing_tier"].astype(str).str.strip().str.upper()

            def component_sum(columns: list[str]) -> pd.Series:
                values = [df[col].fillna(0.0) for col in columns if col in df.columns]
                return sum(values, start=pd.Series(0.0, index=df.index))

            tier_access = component_sum(["tier_delay_constant_ms"])
            if "processing_tier" in df.columns:
                # Local tier constant already represents the onboard propagation
                # term, so exclude it for LOCAL_DEVICE to avoid double counting.
                tier_access = tier_access.where(df["processing_tier"] != "LOCAL_DEVICE", 0.0)
            # Option B: the per-tier fixed access latency
            # (config.TIER_DELAY_CONSTANT_MS: MEC 5, UAV 12, METRO 50, CLOUD 100 ms)
            # is folded into propagation, so the breakdown uses only the four
            # physically modelled components -- transmission, propagation,
            # handover, processing -- with no standalone "fixed delay" term.
            # physical_propagation_delay_ms keeps the onboard/wireless/wired parts
            # alone for the propagation-decomposition figure; total_propagation
            # additionally carries the folded-in tier access latency.
            df["physical_propagation_delay_ms"] = component_sum(
                ["prop_onboard_ms", "propagation_wireless_ms", "propagation_wired_ms"]
            )
            df["total_propagation_delay_ms"] = (
                df["physical_propagation_delay_ms"] + tier_access
            )
            df["handover_component_delay_ms"] = component_sum(
                ["handover_delay_component_ms"]
            )
            df["component_sum_delay_ms"] = (
                component_sum(["trans_delay_ms"])
                + df["total_propagation_delay_ms"]
                + df["handover_component_delay_ms"]
                + component_sum(["processing_delay_ms"])
            )
            df["e2e_component_residual_ms"] = (
                df["total_e2e_delay_ms"] - df["component_sum_delay_ms"]
            )
            df["model"] = model
            all_models_data[model] = df
            available_delay_cols.update(delay_cols)
            print(f"  [OK] {model}: {len(df):,} tasks, {len(delay_cols)} delay columns")
        except Exception as exc:
            print(f"  [FAIL] {model}: {str(exc)[:100]}")

    return all_models_data, [c for c in delay_cols_requested if c in available_delay_cols]


def build_percentile_summary(all_models_data: dict[str, pd.DataFrame], delay_cols: list[str]) -> pd.DataFrame:
    rows = []
    for model, df in all_models_data.items():
        for priority in priority_order:
            subp = df[df["priority_class"] == priority]
            if subp.empty:
                continue
            for col in delay_cols:
                if col not in subp.columns:
                    continue
                values = subp[col].dropna()
                if values.empty:
                    continue
                rows.append(
                    {
                        "model": model,
                        "model_label": model_labels.get(model, model),
                        "priority_class": priority,
                        "delay_metric": col,
                        "count": int(values.size),
                        "mean": values.mean(),
                        "median_p50": values.quantile(0.50),
                        "p90": values.quantile(0.90),
                        "p95": values.quantile(0.95),
                        "p99": values.quantile(0.99),
                        "max": values.max(),
                    }
                )
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "delay_percentile_summary.csv", index=False)
    print("  [DONE] delay_percentile_summary.csv")
    return summary


def plot_metric_percentile_bars(summary: pd.DataFrame) -> None:
    print("\n[SECTION 1] Creating per-delay metric percentile plots (individual by service class)...")
    for metric in summary["delay_metric"].dropna().unique():
        sub = summary[summary["delay_metric"] == metric]
        metric_name = safe_name(metric)

        # Create individual plots (one per service class)
        for priority in priority_order:
            sp = sub[sub["priority_class"] == priority]
            if sp.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 5), dpi=FIGURE_DPI)
            x = np.arange(len(sp))
            labels = sp["model_label"].tolist()
            width = 0.24
            ax.bar(x - width, sp["mean"], width=width, label="Mean", color="#94a3b8", alpha=0.85)
            ax.bar(x, sp["p90"], width=width, label="P90", color="#2563eb", alpha=0.85)
            ax.bar(x + width, sp["p95"], width=width, label="P95", color="#dc2626", alpha=0.85)
            ax.set_title(f"{metric}: {priority}", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=FONTSIZE_AXIS_LABEL)
            ax.set_ylabel("Delay (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA)
            ax.grid(axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            fig.patch.set_facecolor('white')
            fig.tight_layout()
            filename = f"{metric_name}_percentiles_by_model_{priority.lower()}.png"
            fig.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
            plt.close(fig)
            print(f"  [DONE] {filename}")


def plot_component_breakdown(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[SECTION 2] Creating delay component breakdown plots (individual by service class)...")

    # DEADLINE DELAY COMPONENT BREAKDOWN
    print("  [SUBSECTION 2A] Deadline delay component breakdown...")
    deadline_rows = []
    for model, df in all_models_data.items():
        present = [(c, label) for c, label in deadline_delay_component_cols if c in df.columns]
        if not present:
            continue
        for priority in priority_order:
            sub = df[df["priority_class"] == priority]
            if sub.empty:
                continue
            row = {"model": model, "model_label": model_labels.get(model, model), "priority_class": priority}
            for col, label in present:
                row[label] = sub[col].mean()
            deadline_rows.append(row)

    deadline_comp = pd.DataFrame(deadline_rows)
    deadline_comp.to_csv(output_dir / "delay_deadline_component_breakdown_summary.csv", index=False)

    if not deadline_comp.empty:
        deadline_labels = [label for _, label in deadline_delay_component_cols if label in deadline_comp.columns]
        deadline_colors = ["#2563eb", "#f59e0b", "#16a34a", "#7c3aed"]

        for priority in priority_order:
            sp = deadline_comp[deadline_comp["priority_class"] == priority]
            if sp.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 5), dpi=FIGURE_DPI)
            x = np.arange(len(sp))
            bottom = np.zeros(len(sp))
            for i, label in enumerate(deadline_labels):
                vals = sp[label].fillna(0).values
                ax.bar(x, vals, bottom=bottom, label=label, color=deadline_colors[i % len(deadline_colors)], alpha=0.85)
                bottom += vals
            ax.set_title(f"Deadline Delay Components: {priority}", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(sp["model_label"].tolist(), rotation=35, ha="right", fontsize=FONTSIZE_AXIS_LABEL)
            ax.set_ylabel("Mean delay contribution (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA)
            ax.grid(axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            fig.patch.set_facecolor('white')
            fig.tight_layout()
            filename = f"deadline_delay_component_breakdown_by_model_{priority.lower()}.png"
            fig.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
            plt.close(fig)
            print(f"  [DONE] {filename}")

    # E2E DELAY COMPONENT BREAKDOWN
    print("  [SUBSECTION 2B] E2E delay component breakdown...")
    e2e_rows = []
    for model, df in all_models_data.items():
        present = [(c, label) for c, label in e2e_component_cols if c in df.columns]
        if not present:
            continue
        for priority in priority_order:
            sub = df[df["priority_class"] == priority]
            if sub.empty:
                continue
            row = {"model": model, "model_label": model_labels.get(model, model), "priority_class": priority}
            for col, label in present:
                row[label] = sub[col].mean()
            e2e_rows.append(row)

    e2e_comp = pd.DataFrame(e2e_rows)
    e2e_comp.to_csv(output_dir / "delay_e2e_component_breakdown_summary.csv", index=False)

    if not e2e_comp.empty:
        e2e_labels = [label for _, label in e2e_component_cols if label in e2e_comp.columns]
        e2e_colors = ["#2563eb", "#f59e0b", "#7c3aed", "#16a34a", "#dc2626"]

        for priority in priority_order:
            sp = e2e_comp[e2e_comp["priority_class"] == priority]
            if sp.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 5), dpi=FIGURE_DPI)
            x = np.arange(len(sp))
            bottom = np.zeros(len(sp))
            for i, label in enumerate(e2e_labels):
                vals = sp[label].fillna(0).values
                ax.bar(x, vals, bottom=bottom, label=label, color=e2e_colors[i % len(e2e_colors)], alpha=0.85)
                bottom += vals
            ax.set_title(f"E2E Delay Components: {priority}", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(sp["model_label"].tolist(), rotation=35, ha="right", fontsize=FONTSIZE_AXIS_LABEL)
            ax.set_ylabel("Mean delay contribution (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA)
            ax.grid(axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            fig.patch.set_facecolor('white')
            fig.tight_layout()
            filename = f"e2e_delay_component_breakdown_by_model_{priority.lower()}.png"
            fig.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
            plt.close(fig)
            print(f"  [DONE] {filename}")


def plot_objective_percentile_reliability(summary: pd.DataFrame) -> None:
    print("\n[SECTION 3] Creating objective reliability plots (individual by service class)...")
    metric = "objective_delay_ms" if "objective_delay_ms" in set(summary["delay_metric"]) else "tier_delay_ms"
    sub = summary[summary["delay_metric"] == metric]
    if sub.empty:
        return

    percentile_cols = [("median_p50", "P50"), ("p90", "P90"), ("p95", "P95"), ("p99", "P99")]
    colors = ["#94a3b8", "#2563eb", "#f59e0b", "#dc2626"]

    # Create individual plots (one per service class)
    for priority in priority_order:
        sp = sub[sub["priority_class"] == priority]
        if sp.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5), dpi=FIGURE_DPI)
        x = np.arange(len(sp))
        width = 0.18
        for i, (col, label) in enumerate(percentile_cols):
            ax.bar(x + (i - 1.5) * width, sp[col], width=width, label=label, color=colors[i], alpha=0.85)
        ax.set_title(f"Objective Reliability: {priority}", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(sp["model_label"].tolist(), rotation=35, ha="right", fontsize=FONTSIZE_AXIS_LABEL)
        ax.set_ylabel(f"{metric} (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA)
        ax.grid(axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.patch.set_facecolor('white')
        fig.tight_layout()
        filename = f"objective_delay_percentiles_by_model_{priority.lower()}.png"
        fig.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  [DONE] {filename}")


def plot_e2e_comparison(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[SECTION 4] Creating E2E vs Objective comparison plots (individual by service class)...")
    rows = []
    for model, df in all_models_data.items():
        present = [(c, label) for c, label in e2e_cols if c in df.columns]
        if not present:
            continue
        for priority in priority_order:
            sub = df[df["priority_class"] == priority]
            if sub.empty:
                continue
            for col, label in present:
                vals = sub[col].dropna()
                if vals.empty:
                    continue
                rows.append(
                    {
                        "model": model,
                        "model_label": model_labels.get(model, model),
                        "priority_class": priority,
                        "delay_variant": label,
                        "mean": vals.mean(),
                        "p95": vals.quantile(0.95),
                    }
                )
    e2e = pd.DataFrame(rows)
    e2e.to_csv(output_dir / "delay_objective_vs_e2e_summary.csv", index=False)
    if e2e.empty:
        return

    # DQN-focused variant is the clearest for explaining the delay formula.
    plot_model = "dqn" if "dqn" in set(e2e["model"]) else e2e["model"].iloc[0]
    sub = e2e[e2e["model"] == plot_model]
    variants = [label for _, label in e2e_cols if label in set(sub["delay_variant"])]
    colors = plt.get_cmap("tab10").colors

    # Create individual plots (one per service class)
    for priority in priority_order:
        sp = sub[sub["priority_class"] == priority]
        if sp.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5), dpi=FIGURE_DPI)
        x = np.arange(len(variants))
        means = [sp[sp["delay_variant"] == v]["mean"].mean() for v in variants]
        p95s = [sp[sp["delay_variant"] == v]["p95"].mean() for v in variants]
        ax.bar(x - 0.18, means, width=0.36, label="Mean", color=colors[0], alpha=0.85)
        ax.bar(x + 0.18, p95s, width=0.36, label="P95", color=colors[3], alpha=0.85)
        ax.set_title(f"E2E vs Objective: {priority}", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=35, ha="right", fontsize=FONTSIZE_AXIS_LABEL)
        ax.set_ylabel("Delay (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA)
        ax.grid(axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.patch.set_facecolor('white')
        fig.tight_layout()
        filename = f"e2e_and_objective_delay_means_by_model_{priority.lower()}.png"
        fig.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  [DONE] {filename}")


# ============================================================================
# SECTION 0A: PRIORITY 0A - DELAY METRIC TRENDS (Line Plots with P25-P75)
# ============================================================================
def plot_delay_metric_trends(all_models_data: dict[str, pd.DataFrame], delay_cols: list[str]) -> None:
    """Plot delay trends over rounds for key metrics (line plots with P25-P75 percentile shading)."""
    print("\n[SECTION 0A] Priority 0A - Delay Metric Trends (line plots, P25-P75 percentiles)")

    # Key delay metrics to plot
    key_metrics = [
        "e2e_delay_ms",
        "objective_delay_ms",
        "proc_delay_ms",
    ]
    available_metrics = [m for m in key_metrics if m in delay_cols]

    if not available_metrics:
        print("  [SKIP] No key delay metrics found in data")
        return

    for metric in available_metrics:
        for service_class in priority_order:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)

            for model in models:
                if model not in all_models_data:
                    continue

                df = all_models_data[model].copy()

                # Filter by service class
                df_filtered = df[df['priority_class'] == service_class].copy()
                df_clean = df_filtered.dropna(subset=['round', metric])

                if len(df_clean) == 0:
                    continue

                # Group by 50-round batches with P25-P75 percentiles
                df_clean['batch'] = ((df_clean['round'] - 1) // 50).astype(int)
                batch_groups = df_clean.groupby('batch')[metric]
                batch_stats = pd.DataFrame({
                    'mean': batch_groups.mean(),
                    'p25': batch_groups.quantile(0.25),
                    'p75': batch_groups.quantile(0.75),
                    'count': batch_groups.count()
                })

                # Plot line with shading
                round_axis = (batch_stats.index.to_numpy() + 1) * 50
                ax.plot(round_axis, batch_stats['mean'].values,
                       marker='o', label=f"{MODEL_ALIASES[model]} (n={int(batch_stats['count'].iloc[0])})",
                       linewidth=2.5, markersize=5, color=COLORS_MODELS[model], alpha=0.85)

                # Add shaded area for P25-P75 (middle 50% of data)
                ax.fill_between(round_axis,
                               batch_stats['p25'].values,
                               batch_stats['p75'].values,
                               color=COLORS_MODELS[model], alpha=SHADING_ALPHA)

            ax.set_xlabel('Round', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.set_ylabel(f'{metric} (ms)', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.set_facecolor('white')
            ax.legend(loc='best', fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
            ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            plt.tight_layout()
            metric_name = safe_name(metric.removesuffix("_ms"))
            filename = f"{metric_name}_mean_by_round_{service_class.lower()}.png"
            plt.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight')
            print(f"  [DONE] {filename}")
            plt.close()




PROCESSING_TIERS = ["LOCAL_DEVICE", "MEC", "UAV_BS", "CLOUD"]
TIER_TITLES = {
    "LOCAL_DEVICE": "Onboard",
    "MEC": "MEC",
    "UAV_BS": "UAV BS",
    "CLOUD": "Cloud",
}
MODEL_MARKERS = {
    "dqn": "o",
    "double_dqn": "s",
    "ppo": "^",
    "a2c": "D",
    "q_learning": "v",
    "random": "X",
}
MODEL_LINESTYLES = {
    "dqn": "-",
    "double_dqn": "--",
    "ppo": "-.",
    "a2c": ":",
    "q_learning": (0, (5, 2)),
    "random": (0, (1, 2)),
}
P95_CROWD_METRICS = [
    ("total_e2e_delay_ms", "Total E2E delay", "e2e_delay_p95_by_crowd_and_tier"),
    ("trans_delay_ms", "Transmission delay", "transmission_delay_p95_by_crowd_and_tier"),
    ("propagation_wireless_ms", "Wireless propagation delay", "wireless_propagation_delay_p95_by_crowd_and_tier"),
    ("propagation_wired_ms", "Wired propagation delay", "wired_propagation_delay_p95_by_crowd_and_tier"),
    ("total_propagation_delay_ms", "Total propagation delay", "propagation_delay_p95_by_crowd_and_tier"),
    ("processing_delay_ms", "Processing delay", "processing_delay_p95_by_crowd_and_tier"),
]
SAVE_DPI = max(300, FIGURE_DPI)


def _present_models(all_models_data: dict[str, pd.DataFrame]) -> list[str]:
    return [model for model in models if model in all_models_data and not all_models_data[model].empty]


def _model_color(model: str) -> str:
    return COLORS_MODELS.get(model, "#4b5563")


def _save_figure(fig: plt.Figure, stem: str) -> None:
    png_path = plot_output_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [DONE] {png_path.name}")


def _style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis=grid_axis, alpha=0.22, linestyle="-", linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def _priority_deadline(all_models_data: dict[str, pd.DataFrame], priority: str) -> float:
    for df in all_models_data.values():
        if "deadline_ms" not in df.columns:
            continue
        values = df.loc[df["priority_class"] == priority, "deadline_ms"].dropna()
        if not values.empty:
            return float(values.median())
    return np.nan


def _ccdf_points(values: pd.Series, max_points: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    samples = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    samples = np.sort(samples[samples > 0.0])
    count = samples.size
    if count == 0:
        return np.array([]), np.array([])
    if count > max_points:
        indices = np.unique(np.linspace(0, count - 1, max_points).astype(int))
    else:
        indices = np.arange(count)
    survival = (count - indices) / count
    return samples[indices], survival


def write_delay_audit(all_models_data: dict[str, pd.DataFrame]) -> None:
    audit_metrics = [
        "trans_delay_ms",
        "propagation_wireless_ms",
        "propagation_wired_ms",
        "total_propagation_delay_ms",
        "processing_delay_ms",
        "handover_component_delay_ms",
        "component_sum_delay_ms",
        "total_e2e_delay_ms",
    ]
    rows = []
    for model, df in all_models_data.items():
        for priority in priority_order:
            for tier in PROCESSING_TIERS:
                sub = df[
                    (df["priority_class"] == priority)
                    & (df["processing_tier"] == tier)
                ]
                if sub.empty:
                    continue
                row = {
                    "model": model,
                    "priority_class": priority,
                    "processing_tier": tier,
                    "count": len(sub),
                }
                for metric in audit_metrics:
                    if metric not in sub.columns:
                        continue
                    values = sub[metric].dropna()
                    if values.empty:
                        continue
                    row[f"{metric}_mean"] = values.mean()
                    row[f"{metric}_p95"] = values.quantile(0.95)
                residual = sub["e2e_component_residual_ms"].dropna()
                row["e2e_residual_mean_ms"] = residual.mean() if not residual.empty else np.nan
                row["e2e_residual_abs_max_ms"] = residual.abs().max() if not residual.empty else np.nan
                rows.append(row)
    pd.DataFrame(rows).to_csv(
        plot_output_dir / "reconciliation.csv", index=False
    )
    print("  [DONE] reconciliation.csv")


def plot_e2e_ccdf(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[FIGURE 1] End-to-end delay CCDF by priority and tier...")
    available_models = _present_models(all_models_data)
    fig, axes = plt.subplots(
        len(priority_order),
        len(PROCESSING_TIERS),
        figsize=(14.2, 8.6),
        dpi=FIGURE_DPI,
        sharex="row",
        sharey=True,
        squeeze=False,
    )

    for row_index, priority in enumerate(priority_order):
        deadline = _priority_deadline(all_models_data, priority)
        for col_index, tier in enumerate(PROCESSING_TIERS):
            ax = axes[row_index, col_index]
            plotted = False
            for model in available_models:
                df = all_models_data[model]
                values = df.loc[
                    (df["priority_class"] == priority)
                    & (df["processing_tier"] == tier),
                    "total_e2e_delay_ms",
                ]
                x_values, tail_probability = _ccdf_points(values)
                if x_values.size == 0:
                    continue
                plotted = True
                marker_every = max(1, len(x_values) // 11)
                ax.plot(
                    x_values,
                    tail_probability,
                    color=_model_color(model),
                    linestyle=MODEL_LINESTYLES.get(model, "-"),
                    linewidth=1.45,
                    marker=MODEL_MARKERS.get(model, "o"),
                    markersize=2.7,
                    markevery=marker_every,
                    label=MODEL_ALIASES.get(model, model),
                )
            ax.axhline(0.05, color="#64748b", linestyle="--", linewidth=0.8, alpha=0.9)
            ax.axhline(0.01, color="#94a3b8", linestyle=":", linewidth=0.8, alpha=0.9)
            if np.isfinite(deadline) and deadline > 0:
                ax.axvline(deadline, color="#111827", linestyle="--", linewidth=0.9, alpha=0.9)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 1.05)
            if row_index == 0:
                ax.set_title(TIER_TITLES[tier], fontsize=10, fontweight="bold")
            if col_index == 0:
                ax.set_ylabel(f"{priority}\nTail probability", fontsize=9, fontweight="bold")
            if row_index == len(priority_order) - 1:
                ax.set_xlabel("Total E2E delay (ms)", fontsize=9, fontweight="bold")
            if not plotted:
                ax.text(0.5, 0.5, "No allocations", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            _style_axis(ax)

    model_handles = [
        Line2D(
            [0], [0],
            color=_model_color(model),
            linestyle=MODEL_LINESTYLES.get(model, "-"),
            marker=MODEL_MARKERS.get(model, "o"),
            markersize=4,
            linewidth=1.5,
            label=MODEL_ALIASES.get(model, model),
        )
        for model in available_models
    ]
    model_handles.append(
        Line2D([0], [0], color="#111827", linestyle="--", linewidth=0.9, label="Deadline")
    )
    fig.suptitle("End-to-End Delay Tail Distribution", fontsize=12, fontweight="bold", y=0.99)
    fig.legend(
        handles=model_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=min(6, len(model_handles)),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.91])
    _save_figure(fig, "e2e_delay_ccdf_by_service_class_and_tier")


def _crowd_bin_edges(all_models_data: dict[str, pd.DataFrame]) -> np.ndarray:
    loads = pd.concat(
        [
            df["active_devices_this_round"]
            for df in all_models_data.values()
            if "active_devices_this_round" in df.columns
        ],
        ignore_index=True,
    ).dropna()
    if loads.empty:
        return np.arange(0.0, 550.0, 50.0)
    maximum = max(1.0, float(loads.max()))
    step = max(1.0, float(np.ceil(maximum / 10.0)))
    edges = np.arange(0.0, maximum + step, step)
    if edges[-1] < maximum:
        edges = np.append(edges, maximum)
    return edges


def build_crowd_percentile_summary(all_models_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    edges = _crowd_bin_edges(all_models_data)
    rows = []
    for model, df in all_models_data.items():
        if "active_devices_this_round" not in df.columns:
            continue
        bin_ids = pd.cut(
            df["active_devices_this_round"],
            bins=edges,
            labels=False,
            include_lowest=True,
        )
        working = df.assign(_crowd_bin=bin_ids)
        for priority in priority_order:
            for tier in PROCESSING_TIERS:
                scenario = working[
                    (working["priority_class"] == priority)
                    & (working["processing_tier"] == tier)
                ]
                if scenario.empty:
                    continue
                for metric, metric_label, _ in P95_CROWD_METRICS:
                    if metric not in scenario.columns:
                        continue
                    for bin_id in range(len(edges) - 1):
                        values = scenario.loc[
                            scenario["_crowd_bin"] == bin_id, metric
                        ].dropna()
                        if values.empty:
                            continue
                        rows.append(
                            {
                                "model": model,
                                "priority_class": priority,
                                "processing_tier": tier,
                                "metric": metric,
                                "metric_label": metric_label,
                                "load_low": edges[bin_id],
                                "load_high": edges[bin_id + 1],
                                "load_mid": (edges[bin_id] + edges[bin_id + 1]) / 2.0,
                                "count": int(values.size),
                                "p50_ms": values.quantile(0.50),
                                "p95_ms": values.quantile(0.95),
                                "p99_ms": values.quantile(0.99),
                            }
                        )
    summary = pd.DataFrame(rows)
    summary.to_csv(
        plot_output_dir / "delay_metrics_by_crowd_quantile.csv",
        index=False,
    )
    print("  [DONE] delay_metrics_by_crowd_quantile.csv")
    return summary


def plot_p95_metric_vs_crowd(
    all_models_data: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    metric: str,
    metric_label: str,
    output_stem: str,
) -> None:
    available_models = _present_models(all_models_data)
    metric_summary = summary[summary["metric"] == metric]
    fig, axes = plt.subplots(
        len(priority_order),
        len(PROCESSING_TIERS),
        figsize=(14.2, 8.6),
        dpi=FIGURE_DPI,
        sharex=True,
        sharey="row",
        squeeze=False,
    )

    for row_index, priority in enumerate(priority_order):
        deadline = _priority_deadline(all_models_data, priority)
        for col_index, tier in enumerate(PROCESSING_TIERS):
            ax = axes[row_index, col_index]
            plotted = False
            for model in available_models:
                line = metric_summary[
                    (metric_summary["model"] == model)
                    & (metric_summary["priority_class"] == priority)
                    & (metric_summary["processing_tier"] == tier)
                ].sort_values("load_mid")
                if line.empty:
                    continue
                plotted = True
                ax.plot(
                    line["load_mid"],
                    line["p95_ms"],
                    color=_model_color(model),
                    linestyle=MODEL_LINESTYLES.get(model, "-"),
                    marker=MODEL_MARKERS.get(model, "o"),
                    markersize=3.8,
                    linewidth=1.45,
                    label=MODEL_ALIASES.get(model, model),
                )
            if metric == "total_e2e_delay_ms" and np.isfinite(deadline):
                ax.axhline(deadline, color="#111827", linestyle="--", linewidth=0.9, alpha=0.9)
            if row_index == 0:
                ax.set_title(TIER_TITLES[tier], fontsize=10, fontweight="bold")
            if col_index == 0:
                ax.set_ylabel(f"{priority}\nP95 delay (ms)", fontsize=9, fontweight="bold")
            if row_index == len(priority_order) - 1:
                ax.set_xlabel("Connected devices", fontsize=9, fontweight="bold")
            ax.set_ylim(bottom=0.0)
            if not plotted:
                ax.text(
                    0.5,
                    0.5,
                    "No allocations",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                    color="#64748b",
                )
            _style_axis(ax)

    legend_handles = [
        Line2D(
            [0], [0],
            color=_model_color(model),
            linestyle=MODEL_LINESTYLES.get(model, "-"),
            marker=MODEL_MARKERS.get(model, "o"),
            markersize=4,
            linewidth=1.5,
            label=MODEL_ALIASES.get(model, model),
        )
        for model in available_models
    ]
    if metric == "total_e2e_delay_ms":
        legend_handles.append(
            Line2D([0], [0], color="#111827", linestyle="--", linewidth=0.9, label="Deadline")
        )
    fig.suptitle(
        f"P95 {metric_label} Under Crowd Load",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=min(6, len(legend_handles)),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.91])
    _save_figure(fig, output_stem)


def plot_all_p95_metrics_vs_crowd(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[FIGURES 2-7] P95 delay metrics versus crowd load...")
    summary = build_crowd_percentile_summary(all_models_data)
    for metric, metric_label, output_stem in P95_CROWD_METRICS:
        print(f"  Creating {metric_label}...")
        plot_p95_metric_vs_crowd(
            all_models_data,
            summary,
            metric,
            metric_label,
            output_stem,
        )

def build_all_models_comparison_summary(all_models_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    mean_metrics = [
        "trans_delay_ms",
        "total_propagation_delay_ms",
        "physical_propagation_delay_ms",
        "handover_component_delay_ms",
        "processing_delay_ms",
        "prop_onboard_ms",
        "propagation_wireless_ms",
        "propagation_wired_ms",
    ]
    for model in _present_models(all_models_data):
        df = all_models_data[model]
        for priority in priority_order:
            subset = df[df["priority_class"] == priority]
            if subset.empty:
                continue
            row = {
                "model": model,
                "model_label": MODEL_ALIASES.get(model, model),
                "priority_class": priority,
                "count": len(subset),
            }
            for metric in mean_metrics:
                values = subset[metric].dropna()
                row[f"{metric}_mean"] = values.mean() if not values.empty else np.nan
            e2e = subset["total_e2e_delay_ms"].dropna()
            row["e2e_mean_ms"] = e2e.mean() if not e2e.empty else np.nan
            row["e2e_p50_ms"] = e2e.quantile(0.50) if not e2e.empty else np.nan
            rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(
        plot_output_dir / "model_summary.csv",
        index=False,
    )
    print("  [DONE] model_summary.csv")
    return summary


def _style_model_panel(ax: plt.Axes, positions: np.ndarray, tick_labels: list[str]) -> None:
    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, rotation=18, ha="right")
    ax.set_ylabel("Delay (ms)")
    ax.grid(axis="y", color="#d1d5db", linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("white")
    ax.margins(x=0.06)


def _place_legend_above(
    ax: plt.Axes,
    ncol: int,
    handles: list[Line2D] | None = None,
) -> None:
    legend_options = {
        "loc": "lower center",
        "bbox_to_anchor": (0.5, 1.02),
        "ncol": ncol,
        "frameon": False,
        "fontsize": 7.8,
        "borderaxespad": 0.0,
        "columnspacing": 1.1,
        "handletextpad": 0.5,
    }
    if handles is None:
        ax.legend(**legend_options)
    else:
        ax.legend(handles=handles, **legend_options)


def plot_all_models_delay_comparison(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[DELAY COMPARISON] Saving individual comparison panels...")
    summary = build_all_models_comparison_summary(all_models_data)
    available_models = _present_models(all_models_data)
    if summary.empty or not available_models:
        print("  [SKIP] No comparison data available")
        return

    positions = np.arange(len(available_models), dtype=float)
    tick_labels = [MODEL_ALIASES.get(model, model) for model in available_models]
    component_defs = [
        ("trans_delay_ms_mean", "Transmission", "#4477AA"),
        ("total_propagation_delay_ms_mean", "Propagation", "#228833"),
        ("handover_component_delay_ms_mean", "Handover", "#999999"),
        ("processing_delay_ms_mean", "Processing", "#EE7733"),
    ]
    outcome_defs = [
        ("e2e_mean_ms", "Mean", "#4477AA"),
        ("e2e_p50_ms", "P50", "#CC6677"),
    ]
    propagation_defs = [
        ("prop_onboard_ms_mean", "Onboard", "#BBBBBB"),
        ("propagation_wireless_ms_mean", "Wireless", "#44AA99"),
        ("propagation_wired_ms_mean", "Wired", "#AA4499"),
    ]

    for priority in priority_order:
        priority_summary = (
            summary[summary["priority_class"] == priority]
            .set_index("model")
            .reindex(available_models)
        )
        priority_token = priority.lower()

        fig, ax = plt.subplots(figsize=(5.5, 4.1), dpi=FIGURE_DPI)
        bottom = np.zeros(len(available_models), dtype=float)
        for metric, label, color in component_defs:
            values = priority_summary[metric].to_numpy(dtype=float)
            ax.bar(
                positions,
                values,
                0.66,
                bottom=bottom,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.45,
            )
            bottom += np.nan_to_num(values)
        ax.plot(
            positions,
            priority_summary["e2e_mean_ms"],
            linestyle="none",
            marker="D",
            markersize=4.5,
            markerfacecolor="white",
            markeredgecolor="#111111",
            label="Actual mean E2E",
        )
        _style_model_panel(ax, positions, tick_labels)
        ax.set_ylabel("Mean delay (ms)")
        _place_legend_above(ax, ncol=3)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
        _save_figure(fig, f"e2e_components_{priority_token}")

        fig, ax = plt.subplots(figsize=(5.5, 4.1), dpi=FIGURE_DPI)
        bar_width = 0.30
        for offset, (metric, label, color) in zip([-0.17, 0.17], outcome_defs):
            ax.bar(
                positions + offset,
                priority_summary[metric],
                bar_width,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.45,
            )
        _style_model_panel(ax, positions, tick_labels)
        ax.set_ylabel("Complete E2E delay (ms)")
        _place_legend_above(ax, ncol=2)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        _save_figure(fig, f"e2e_meanp50_{priority_token}")

        fig, ax = plt.subplots(figsize=(5.5, 4.1), dpi=FIGURE_DPI)
        propagation_width = 0.23
        for propagation_index, (metric, label, color) in enumerate(propagation_defs):
            ax.bar(
                positions + (propagation_index - 1) * propagation_width,
                priority_summary[metric],
                propagation_width,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.45,
            )
        ax.plot(
            positions,
            priority_summary["physical_propagation_delay_ms_mean"],
            linestyle="none",
            marker="D",
            markersize=4.5,
            markerfacecolor="white",
            markeredgecolor="#111111",
            label="Total propagation",
        )
        _style_model_panel(ax, positions, tick_labels)
        ax.set_ylabel("Mean propagation delay (ms)")
        _place_legend_above(ax, ncol=2)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
        _save_figure(fig, f"propagation_components_{priority_token}")

def _ecdf_points(values: pd.Series, max_points: int = 1800) -> tuple[np.ndarray, np.ndarray]:
    samples = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    samples = np.sort(samples[np.isfinite(samples) & (samples >= 0.0)])
    count = samples.size
    if count == 0:
        return np.array([]), np.array([])
    if count > max_points:
        indices = np.unique(np.linspace(0, count - 1, max_points).astype(int))
    else:
        indices = np.arange(count)
    cumulative_probability = (indices + 1) / count
    return samples[indices], cumulative_probability


def plot_all_models_e2e_cdf(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[E2E CDF] Saving individual empirical-CDF panels...")
    available_models = _present_models(all_models_data)
    if not available_models:
        print("  [SKIP] No CDF data available")
        return

    model_handles = [
        Line2D(
            [0],
            [0],
            color=_model_color(model),
            linestyle=MODEL_LINESTYLES.get(model, "-"),
            linewidth=2.1 if model == "dqn" else 1.45,
            label=MODEL_ALIASES.get(model, model),
        )
        for model in available_models
    ]
    statistic_handles = [
        Line2D(
            [0],
            [0],
            color="#111827",
            marker="o",
            linestyle="none",
            markersize=4.5,
            label="P50 on curve",
        ),
        Line2D(
            [0],
            [0],
            color="#111827",
            marker="|",
            linestyle="none",
            markersize=8,
            label="Mean at baseline",
        ),
    ]

    for priority_index, priority in enumerate(priority_order):
        fig, ax = plt.subplots(figsize=(5.8, 4.1), dpi=FIGURE_DPI)
        plotted = False
        for model in available_models:
            values = all_models_data[model].loc[
                all_models_data[model]["priority_class"] == priority,
                "total_e2e_delay_ms",
            ].dropna()
            x_values, cdf_values = _ecdf_points(values)
            if x_values.size == 0:
                continue
            plotted = True
            color = _model_color(model)
            linewidth = 2.1 if model == "dqn" else 1.45
            alpha = 1.0 if model == "dqn" else 0.9
            ax.plot(
                x_values,
                cdf_values,
                color=color,
                linestyle=MODEL_LINESTYLES.get(model, "-"),
                linewidth=linewidth,
                alpha=alpha,
            )
            p50 = float(values.quantile(0.50))
            mean = float(values.mean())
            ax.plot(
                p50,
                0.50,
                marker=MODEL_MARKERS.get(model, "o"),
                markersize=4.5,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                linestyle="none",
                zorder=4,
            )
            ax.vlines(mean, 0.0, 0.045, color=color, linewidth=1.25, alpha=alpha)

        ax.axhline(0.50, color="#64748b", linestyle="--", linewidth=0.75, alpha=0.8)
        ax.set_xlabel("Complete E2E delay (ms)", fontsize=9)
        ax.set_ylabel("Empirical cumulative probability", fontsize=9)
        ax.set_ylim(0.0, 1.01)
        ax.margins(x=0.02)
        _style_axis(ax)
        _place_legend_above(
            ax,
            ncol=4,
            handles=model_handles + statistic_handles,
        )
        if not plotted:
            ax.text(0.5, 0.5, "No samples", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.84])
        priority_token = priority.lower()
        _save_figure(fig, f"e2e_cdf_{priority_token}")

def plot_delay_trends_by_service_class(all_models_data: dict[str, pd.DataFrame]) -> None:
    """Create one per-round trend figure for each delay type and service class.

    Each figure overlays all models as mean-per-50-round-batch lines using the
    shared line-clarity styling (dash, marker, and halo with no shading band).
    The filename starts with the delay type and then describes the data view.
    """
    print("\n[DELAY TRENDS] Per-round mean delay by service class")
    print(f"               {len(DELAY_TREND_METRICS)} metrics x {len(priority_order)} service classes")

    for param_col, param_label, filename_prefix in DELAY_TREND_METRICS:
        for service_class in priority_order:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)

            has_data = False
            max_devices_seen = 0.0
            for model in models:
                if model not in all_models_data:
                    continue

                df = all_models_data[model].copy()

                if param_col not in df.columns:
                    continue

                df_filtered = df[df["priority_class"] == service_class].copy()
                df_clean = df_filtered.dropna(subset=["round", param_col])

                if len(df_clean) == 0:
                    continue

                has_data = True
                # Group by 50-round batches, but plot against the mean number of
                # connected devices in each batch (crowd load) rather than the
                # round index -- devices grow ~1:1 with rounds, so this is the
                # same curve on a physically meaningful, load-based x-axis that
                # matches the P95-vs-load figures.
                df_clean["batch"] = ((df_clean["round"] - 1) // 50).astype(int)
                grouped = df_clean.groupby("batch")
                batch_stats = grouped[param_col].mean()
                if "active_devices_this_round" in df_clean.columns:
                    device_axis = (
                        grouped["active_devices_this_round"].mean()
                        .reindex(batch_stats.index).to_numpy()
                    )
                else:
                    device_axis = (batch_stats.index.to_numpy() + 1) * 50
                max_devices_seen = max(max_devices_seen, float(np.nanmax(device_axis)))
                style = model_style(model)
                line, = ax.plot(device_axis, batch_stats.values,
                       marker=style["marker"], label=MODEL_ALIASES[model],
                       linewidth=style["lw"], markersize=style["ms"],
                       markevery=model_markevery(model, len(device_axis), n_markers=6),
                       color=COLORS_MODELS[model], zorder=style["zorder"])
                apply_line_style(line, model)

            if not has_data:
                ax.text(0.5, 0.5, "No Data", ha="center", va="center", fontsize=14, transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.set_xlabel("Connected devices", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
                upper = int(np.ceil(max_devices_seen / 50.0) * 50)
                tick_step = max(50, int(np.ceil(upper / 500.0)) * 50)
                ax.set_xticks(np.arange(tick_step, upper + 1, tick_step))
                ax.set_xlim(0, upper)
                ax.set_ylabel(param_label, fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
                ax.legend(loc="best", fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
                ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)

            ax.set_facecolor("white")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            plt.tight_layout()
            filename = f"{filename_prefix.replace('_delay', '')}_mean_{service_class.lower()}.png"
            plt.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
            print(f"  [DONE] {filename}")
            plt.close()


def plot_delay_p95_vs_crowd_by_class(all_models_data: dict[str, pd.DataFrame]) -> None:
    """Angle 2 - worst-case under load. One standalone figure per service class:
    P95 E2E delay versus crowd load (connected devices), all models. The P95 twin
    of the mean-vs-crowd figures."""
    print("\n[BY-CLASS P95 vs CROWD] Per-class P95 E2E delay under crowd load")
    available_models = _present_models(all_models_data)
    edges = _crowd_bin_edges(all_models_data)
    mids = (edges[:-1] + edges[1:]) / 2.0
    for priority in priority_order:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
        plotted = False
        for model in available_models:
            df = all_models_data[model]
            sub = df[df["priority_class"] == priority]
            if sub.empty or "active_devices_this_round" not in sub.columns:
                continue
            bin_ids = pd.cut(sub["active_devices_this_round"], bins=edges, include_lowest=True, labels=False)
            p95 = (
                sub.groupby(bin_ids)["total_e2e_delay_ms"]
                .quantile(0.95)
                .reindex(range(len(mids)))
            )
            if p95.dropna().empty:
                continue
            plotted = True
            style = model_style(model)
            line, = ax.plot(
                mids, p95.to_numpy(), color=COLORS_MODELS[model], label=MODEL_ALIASES[model],
                marker=style["marker"], markersize=style["ms"], linewidth=style["lw"],
                zorder=style["zorder"],
            )
            apply_line_style(line, model)
        ax.set_xlabel("Connected devices", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.set_ylabel("P95 E2E delay (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.set_ylim(bottom=0.0)
        ax.set_facecolor("white")
        if not plotted:
            ax.text(0.5, 0.5, "No samples", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.legend(loc="best", fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
        ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _save_figure(fig, f"e2e_p95_load_{priority.lower()}")


def plot_delay_percentiles_by_class(all_models_data: dict[str, pd.DataFrame]) -> None:
    """Angle 3 - percentiles. One standalone figure per service class:
    grouped P50/P95/P99 bars per model (bar opacity encodes the percentile).
    The P95/P99 heights expose the tail gap even when miss-rate is 0
    (as for mMTC, whose delays sit well below the deadline for every model)."""
    print("\n[BY-CLASS PERCENTILES] Per-class P50/P95/P99 delay")
    available_models = _present_models(all_models_data)
    percentiles = [(0.50, "P50", 0.95), (0.95, "P95", 0.75), (0.99, "P99", 0.55)]
    for priority in priority_order:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
        x = np.arange(len(available_models), dtype=float)
        width = 0.26
        bar_colors = [COLORS_MODELS[m] for m in available_models]
        for offset_index, (quantile, label, alpha) in enumerate(percentiles):
            values = [
                all_models_data[m]
                .loc[
                    all_models_data[m]["priority_class"] == priority,
                    "total_e2e_delay_ms",
                ]
                .quantile(quantile)
                for m in available_models
            ]
            ax.bar(
                x + (offset_index - 1) * width, values, width, color=bar_colors, alpha=alpha,
                edgecolor="white", linewidth=0.4, label=label,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_ALIASES[m] for m in available_models], rotation=25, ha="right", fontsize=FONTSIZE_LEGEND)
        ax.set_ylabel("E2E delay (ms)", fontsize=FONTSIZE_AXIS_LABEL, fontweight="bold")
        ax.set_facecolor("white")
        ax.legend(loc="best", fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL,
                  title="bar opacity = P50/P95/P99")
        ax.grid(True, axis="y", alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _save_figure(fig, f"e2e_percentiles_{priority.lower()}")


def _shaded_metric_column(frame: pd.DataFrame, metric: str) -> str | None:
    candidates = SHADED_METRIC_SPECS[metric]["columns"]
    return next((column for column in candidates if column in frame.columns), None)


def _shaded_metric_source(frame: pd.DataFrame, metric: str, column: str) -> str:
    if metric == "e2e":
        candidates = ("complete_latency_ms", "e2e_delay_incl_tx_ms", "e2e_delay_ms")
        return next((name for name in candidates if name in frame.columns), column)
    if metric == "propagation":
        parts = [
            name
            for name in (
                "prop_onboard_ms",
                "propagation_wireless_ms",
                "propagation_wired_ms",
            )
            if name in frame.columns
        ]
        if "tier_delay_constant_ms" in frame.columns:
            parts.append("tier_delay_constant_ms (non-local)")
        return " + ".join(parts) or column
    return column


def build_shaded_delay_summary(
    all_models_data: dict[str, pd.DataFrame],
    selected_metrics: list[str],
    bin_width: int,
) -> pd.DataFrame:
    """Summarize task variability by metric, class, model, and load bin."""
    maximum_values = [
        pd.to_numeric(frame["active_devices_this_round"], errors="coerce").max()
        for frame in all_models_data.values()
        if "active_devices_this_round" in frame.columns
    ]
    maximum_values = [value for value in maximum_values if pd.notna(value)]
    if not maximum_values:
        raise RuntimeError("No connected-device data is available for shaded plots.")

    maximum_devices = float(max(maximum_values))
    upper_edge = max(bin_width, int(np.ceil(maximum_devices / bin_width) * bin_width))
    edges = np.arange(0, upper_edge + bin_width + 1, bin_width, dtype=float)
    midpoints = (edges[:-1] + edges[1:]) / 2.0
    records: list[dict[str, object]] = []

    for metric in selected_metrics:
        for service_class in priority_order:
            for model, frame in all_models_data.items():
                metric_column = _shaded_metric_column(frame, metric)
                if metric_column is None or "active_devices_this_round" not in frame.columns:
                    continue
                class_mask = (
                    frame["priority_class"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .eq(str(service_class).upper())
                )
                subset = pd.DataFrame(
                    {
                        "active_devices_this_round": pd.to_numeric(
                            frame.loc[class_mask, "active_devices_this_round"],
                            errors="coerce",
                        ),
                        "delay_ms": pd.to_numeric(
                            frame.loc[class_mask, metric_column], errors="coerce"
                        ),
                    }
                ).dropna()
                subset = subset[subset["delay_ms"] >= 0.0]
                if subset.empty:
                    continue

                subset["load_bin"] = pd.cut(
                    subset["active_devices_this_round"],
                    bins=edges,
                    include_lowest=True,
                    labels=False,
                )
                grouped = subset.groupby("load_bin", observed=False)["delay_ms"]
                stats = pd.DataFrame(
                    {
                        "count": grouped.size(),
                        "mean_ms": grouped.mean(),
                        "std_ms": grouped.std(),
                        "p25_ms": grouped.quantile(0.25),
                        "median_ms": grouped.quantile(0.50),
                        "p75_ms": grouped.quantile(0.75),
                        "p95_ms": grouped.quantile(0.95),
                        "p99_ms": grouped.quantile(0.99),
                    }
                ).reindex(range(len(midpoints)))

                for bin_index, row in stats.iterrows():
                    if pd.isna(row["mean_ms"]):
                        continue
                    records.append(
                        {
                            "delay_metric": metric,
                            "metric_label": SHADED_METRIC_SPECS[metric]["label"],
                            "priority_class": service_class,
                            "model": model,
                            "metric_source": _shaded_metric_source(
                                frame, metric, metric_column
                            ),
                            "load_bin_start": edges[int(bin_index)],
                            "load_bin_end": edges[int(bin_index) + 1],
                            "connected_devices": midpoints[int(bin_index)],
                            "count": int(row["count"]),
                            "mean_ms": float(row["mean_ms"]),
                            "std_ms": float(row["std_ms"]),
                            "p25_ms": float(row["p25_ms"]),
                            "median_ms": float(row["median_ms"]),
                            "p75_ms": float(row["p75_ms"]),
                            "p95_ms": float(row["p95_ms"]),
                            "p99_ms": float(row["p99_ms"]),
                        }
                    )

    summary = pd.DataFrame.from_records(records)
    if summary.empty:
        raise RuntimeError("No shaded delay summaries could be computed.")
    return summary


def _shaded_band_limits(
    rows: pd.DataFrame, band: str
) -> tuple[np.ndarray, np.ndarray]:
    mean = rows["mean_ms"].to_numpy(dtype=float)
    if band == "std":
        spread = rows["std_ms"].fillna(0.0).to_numpy(dtype=float)
        return np.clip(mean - spread, 0.0, None), mean + spread
    return (
        rows["p25_ms"].to_numpy(dtype=float),
        rows["p75_ms"].to_numpy(dtype=float),
    )


def _style_shaded_axis(axis: plt.Axes) -> None:
    axis.set_facecolor("white")
    axis.grid(
        True,
        alpha=max(GRID_ALPHA, 0.18),
        linestyle=GRID_LINESTYLE,
        linewidth=GRID_LINEWIDTH,
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(labelsize=9)


def _plot_shaded_service_class(
    axis: plt.Axes,
    summary: pd.DataFrame,
    metric: str,
    service_class: str,
    available_models: list[str],
    band: str,
    band_alpha: float,
) -> None:
    plotted = False
    for model in available_models:
        rows = summary[
            summary["delay_metric"].eq(metric)
            & summary["priority_class"].eq(service_class)
            & summary["model"].eq(model)
        ].sort_values("connected_devices")
        if rows.empty:
            continue
        plotted = True
        x_values = rows["connected_devices"].to_numpy(dtype=float)
        mean = rows["mean_ms"].to_numpy(dtype=float)
        lower, upper = _shaded_band_limits(rows, band)

        axis.fill_between(
            x_values,
            lower,
            upper,
            color=_model_color(model),
            alpha=band_alpha,
            linewidth=0,
            zorder=1,
        )
        axis.plot(
            x_values,
            mean,
            color=_model_color(model),
            linestyle=SHADED_MODEL_LINESTYLES.get(model, "-"),
            marker=SHADED_MODEL_MARKERS.get(model, "o"),
            markevery=SHADED_MODEL_MARK_EVERY.get(model, 1),
            markersize=5.5,
            linewidth=2.2,
            label=MODEL_ALIASES.get(model, model),
            zorder=SHADED_MODEL_ZORDER.get(model, 3),
        )

    if not plotted:
        axis.text(
            0.5,
            0.5,
            "No samples",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    else:
        axis.legend(
            loc="upper left",
            fontsize=FONTSIZE_LEGEND,
            framealpha=LEGEND_FRAMEALPHA,
            ncol=LEGEND_NCOL,
        )

    metric_summary = summary[summary["delay_metric"].eq(metric)]
    maximum_devices = float(metric_summary["load_bin_end"].max())
    tick_step = max(50, int(np.ceil(maximum_devices / 500.0)) * 50)
    axis.set_xlim(0.0, maximum_devices)
    axis.set_xticks(np.arange(tick_step, maximum_devices + 1, tick_step))
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel("Connected devices", fontsize=FONTSIZE_AXIS_LABEL)
    axis.set_ylabel(
        SHADED_METRIC_SPECS[metric]["label"],
        fontsize=FONTSIZE_AXIS_LABEL,
    )
    _style_shaded_axis(axis)


def _save_shaded_delay_plots(
    summary: pd.DataFrame,
    metric: str,
    available_models: list[str],
    band: str,
    band_alpha: float,
) -> None:
    filename_prefix = SHADED_METRIC_SPECS[metric]["filename"]
    for service_class in priority_order:
        fig, axis = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
        _plot_shaded_service_class(
            axis,
            summary,
            metric,
            service_class,
            available_models,
            band,
            band_alpha,
        )
        fig.patch.set_facecolor("white")
        fig.tight_layout()
        path = shaded_output_dir / (
            f"{filename_prefix}_shaded_{band}_{service_class.lower()}.png"
        )
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  [DONE] shaded/{path.name}")


def create_shaded_delay_plot_set(
    all_models_data: dict[str, pd.DataFrame],
    selected_metrics: list[str],
    band_selection: str,
    bin_width: int,
    band_alpha: float,
) -> None:
    print("\n[SHADED DELAY PLOT SET] Creating task-variability panels...")
    summary = build_shaded_delay_summary(
        all_models_data,
        selected_metrics,
        bin_width,
    )
    shaded_output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = shaded_output_dir / "delay_shaded_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"  [DONE] shaded/{summary_path.name}")
    if "e2e" in set(summary["delay_metric"]):
        e2e_summary_path = shaded_output_dir / "e2e_delay_shaded_summary.csv"
        summary[summary["delay_metric"].eq("e2e")].to_csv(
            e2e_summary_path,
            index=False,
        )
        print(f"  [DONE] shaded/{e2e_summary_path.name}")

    available_metrics = [
        metric
        for metric in selected_metrics
        if metric in set(summary["delay_metric"])
    ]
    available_models = _present_models(all_models_data)
    bands = ("std", "iqr") if band_selection == "both" else (band_selection,)
    for band in bands:
        for metric in available_metrics:
            _save_shaded_delay_plots(
                summary,
                metric,
                available_models,
                band,
                band_alpha,
            )

    print(f"Shaded delay plots saved to: {shaded_output_dir}")
    print("Band semantics: within-bin task variability, not confidence intervals.")


def create_delay_plot_set(all_models_data: dict[str, pd.DataFrame]) -> None:
    print("\n[DELAY PLOT SET] Creating individual delay panels...")
    write_delay_audit(all_models_data)
    plot_all_models_delay_comparison(all_models_data)
    plot_all_models_e2e_cdf(all_models_data)
    plot_delay_trends_by_service_class(all_models_data)
    plot_delay_p95_vs_crowd_by_class(all_models_data)
    plot_delay_percentiles_by_class(all_models_data)


def main() -> None:
    args = parse_args()
    all_models_data, delay_cols = load_model_data()
    if not all_models_data:
        print("No models loaded. Exiting.")
        return
    if not delay_cols:
        print("No delay columns found. Exiting.")
        return

    create_delay_plot_set(all_models_data)
    selected_metrics = list(args.metrics) if args.metrics else list(SHADED_METRIC_ORDER)
    create_shaded_delay_plot_set(
        all_models_data,
        selected_metrics,
        args.band,
        args.bin_width,
        args.band_alpha,
    )

    print("\n" + "=" * 100)
    print(f"Delay plots and summaries saved to: {plot_output_dir}")
    print(f"Shaded plots and summaries saved to: {shaded_output_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from visualization.plot_config import (
        COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
        FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, GRID_ALPHA, GRID_LINEWIDTH,
        SERVICE_CLASSES, LEGEND_NCOL, LEGEND_FRAMEALPHA
    )
except ModuleNotFoundError:
    from plot_config import (  # type: ignore[reportMissingImports]
        COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
        FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, GRID_ALPHA, GRID_LINEWIDTH,
        SERVICE_CLASSES, LEGEND_NCOL, LEGEND_FRAMEALPHA
    )

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_PLOTTING = True
except ModuleNotFoundError:
    plt = None
    sns = None
    HAS_PLOTTING = False


PRIORITY_ORDER = SERVICE_CLASSES
MODEL_ORDER = ACTIVE_MODELS
TIER_ORDER = ["LOCAL_DEVICE", "MEC", "MEC_COLLAB", "UAV_BS", "METRO", "CLOUD"]
CONNECTION_ORDER = ["MEC", "UAV_BS", "METRO", "CLOUD", "LOCAL_DEVICE", "FAILED", "OTHER"]
TIER_COLORS = {
    "LOCAL_DEVICE": "#4b5563",
    "MEC": "#2563eb",
    "MEC_COLLAB": "#f97316",
    "UAV_BS": "#16a34a",
    "METRO": "#7c3aed",
    "CLOUD": "#dc2626",
    "FAILED": "#be185d",  # distinct from OTHER -- this is a task that never got assigned a server, not an unrecognized value
    "OTHER": "#94a3b8",
}

NUMERIC_MEAN_COLUMNS = [
    "reward", "delay_ms", "cost", "energy", "battery_remaining_j",
    "device_battery_before_j", "device_battery_after_j", "device_battery_ratio", "battery_capacity_j",
    "device_tx_energy_j", "device_rx_energy_j", "device_local_compute_energy_j",
    "device_energy_j", "processing_delay_ms", "service_time_ms", "valid_count",
    "mec_peak_future", "uav_peak_future", "cloud_peak_future",
]

RATE_COLUMNS = [
    "deadline_missed", "success", "mobility_violation", "completion_before_exit",
    "handover_failure_flag", "rule_mask_violation", "mmtc_mec_reserved_flag",
    "embb_edge_over_threshold_flag",
]

CSV_COLUMNS = {
    "round", "priority", "priority_class", "allocated_tier", "offloading_tier", "selected_tier",
    "connected_bs", "selected_server_type", "allocated_server", "selected_server_id",
    "reward", "delay_ms", "cost", "energy", "battery_remaining_j",
    "device_battery_before_j", "device_battery_after_j", "device_battery_ratio", "battery_capacity_j",
    "device_tx_energy_j", "device_rx_energy_j", "device_local_compute_energy_j",
    "processing_delay_ms", "proc_delay_ms", "service_time_ms", "valid_count",
    "deadline_missed", "success", "status", "mobility_violation", "completion_before_exit",
    "handover_executed", "chosen_rssi_dbm", "RSSI_dBm", "distance_to_bs", "distance_to_bs_m",
    "handover_failure_flag", "rule_mask_violation", "mmtc_mec_reserved_flag",
    "embb_edge_over_threshold_flag", "mec_peak_future", "uav_peak_future", "cloud_peak_future",
}

DECISION_QUALITY_COLUMNS = {
    "decision_idx", "time_ms", "vehicle_id", "chosen_bs", "oracle_bs",
    "chosen_rssi_dbm", "oracle_rssi_dbm", "regret_sig_norm", "speed_norm",
    "distance_m", "handover_flag", "pingpong_flag", "prev_bs", "target_bs",
    "target_rssi_dbm", "target_rssi_gain_db", "best_available_bs",
    "best_available_rssi_dbm", "chosen_cpu_util", "chosen_mem_util",
    "oracle_cpu_util", "oracle_mem_util", "load_regret", "q_margin",
}
SAMPLE_COLUMNS = [
    "model", "priority_class", "reward", "delay_ms", "battery_remaining_j",
    "device_energy_j", "processing_delay_ms", "service_time_ms", "valid_count",
]


def _norm_path(path):
    return Path(path).expanduser().resolve()


def _display_model(model):
    labels = {
        "random": "Random",
        "q_learning": "Q-learning",
        "dqn": "DQN",
        "double_dqn": "Double DQN",
        "ppo": "PPO",
        "a2c": "A2C",
    }
    return labels.get(str(model), str(model))


def _normalize_priority(value):
    if pd.isna(value):
        return np.nan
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


def _normalize_tier(value):
    if pd.isna(value):
        return "UNKNOWN"
    text = str(value).strip().upper().replace(" ", "_").replace("-", "_")
    aliases = {
        "LOCAL": "LOCAL_DEVICE", "LOCAL_DEVICE": "LOCAL_DEVICE", "DEVICE": "LOCAL_DEVICE",
        "MEC": "MEC", "EDGE": "MEC", "MEC_COLLAB": "MEC_COLLAB",
        "MEC_COLLABORATION": "MEC_COLLAB", "UAV": "UAV_BS", "UAV_BS": "UAV_BS",
        "UAV_BASE_STATION": "UAV_BS", "METRO": "METRO", "CLOUD": "CLOUD",
    }
    return aliases.get(text, text)



def _normalize_connection_type(value):
    # Blank/NaN means the task never got assigned a server (see
    # comparison_runner.py's task.fail() path -- selected_server_type is
    # only ever set on success) -- that's a real, meaningful category
    # ("FAILED"), not the same thing as a value that IS present but
    # doesn't match any known tier ("OTHER").
    if pd.isna(value):
        return "FAILED"
    text = str(value).strip().upper().replace(" ", "_").replace("-", "_")
    if not text or text in {"NAN", "NONE", "NULL"}:
        return "FAILED"
    if text.startswith("MEC") or text == "EDGE":
        return "MEC"
    if text.startswith("UAV"):
        return "UAV_BS"
    if text.startswith("METRO"):
        return "METRO"
    if text.startswith("CLOUD"):
        return "CLOUD"
    if text.startswith("LOCAL") or text == "DEVICE":
        return "LOCAL_DEVICE"
    tier = _normalize_tier(text)
    return tier if tier in CONNECTION_ORDER else "OTHER"
def _mobility_root(evaluation_dir):
    root = Path(evaluation_dir)
    if root.name.lower() == "offloading":
        return root.parent / "mobility"
    if (root / "mobility").is_dir():
        return root / "mobility"
    return root.parent / "mobility"


def _fallback_model_root(model):
    return Path(tempfile.gettempdir()) / "SmartCityEdgeSim" / "evaluation_fallback" / model


def _decision_quality_path(evaluation_dir, model):
    return _mobility_root(evaluation_dir) / model / "decision_quality.csv"


def _decision_quality_paths(evaluation_dir, model):
    primary = _decision_quality_path(evaluation_dir, model)
    fallback = _fallback_model_root(model) / "mobility" / "decision_quality.csv"
    paths = [fallback, primary] if fallback.is_file() else [primary, fallback]
    seen = set()
    out = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _model_csv_path(evaluation_dir, model):
    return Path(evaluation_dir) / model / f"{model}_offloading_results.csv"


def _model_csv_paths(evaluation_dir, model):
    primary = _model_csv_path(evaluation_dir, model)
    fallback = _fallback_model_root(model) / "offloading" / f"{model}_offloading_results.csv"
    paths = [fallback, primary] if fallback.is_file() else [primary, fallback]
    seen = set()
    out = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _discover_models(evaluation_dir, requested=None):
    candidates = requested if requested else MODEL_ORDER
    return [m for m in candidates if any(path.is_file() for path in _model_csv_paths(evaluation_dir, m))]


def _coerce_numeric(df, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def _prepare_chunk(df, model):
    df = df.copy()
    df["model"] = model
    if "priority_class" in df.columns:
        priority = df["priority_class"]
    elif "priority" in df.columns:
        priority = df["priority"]
    else:
        priority = pd.Series(np.nan, index=df.index)
    df["priority_class"] = priority.map(_normalize_priority)
    df = df[df["priority_class"].isin(PRIORITY_ORDER)].copy()
    if df.empty:
        return df

    if "round" not in df.columns:
        df["round"] = np.nan
    df["round"] = pd.to_numeric(df["round"], errors="coerce")

    if "processing_delay_ms" not in df.columns and "proc_delay_ms" in df.columns:
        df["processing_delay_ms"] = df["proc_delay_ms"]

    for col in NUMERIC_MEAN_COLUMNS + RATE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    _coerce_numeric(df, NUMERIC_MEAN_COLUMNS + RATE_COLUMNS)

    tx = df["device_tx_energy_j"].fillna(0.0)
    rx = df["device_rx_energy_j"].fillna(0.0)
    local = df["device_local_compute_energy_j"].fillna(0.0)
    df["device_energy_j"] = tx + rx + local
    df["energy"] = df["energy"].fillna(df["device_energy_j"])

    if "success" in df.columns:
        df["success"] = df["success"].fillna(0.0)
    if "status" in df.columns:
        status_success = df["status"].astype(str).str.lower().isin({"success", "completed", "done"})
        df["success"] = df["success"].fillna(status_success.astype(float))

    tier_source = None
    for col in ("allocated_tier", "offloading_tier", "selected_tier"):
        if col in df.columns:
            tier_source = df[col]
            break
    df["allocated_tier"] = tier_source.map(_normalize_tier) if tier_source is not None else "UNKNOWN"
    return df


def _read_chunks(evaluation_dir, model, chunksize):
    last_exc = None
    for path in _model_csv_paths(evaluation_dir, model):
        if not path.is_file():
            continue
        try:
            for chunk in pd.read_csv(path, sep=";", chunksize=chunksize, usecols=lambda col: col in CSV_COLUMNS, low_memory=False):
                prepared = _prepare_chunk(chunk, model)
                if not prepared.empty:
                    yield prepared
            return
        except OSError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        print(f"[PLOT] Skipped unreadable CSV for {model}: {last_exc}", flush=True)


def _sample_by_group(df, sample_per_group, per_chunk=False):
    if df.empty:
        return df
    limit = max(50, min(250, sample_per_group // 8)) if per_chunk else sample_per_group
    sampled = []
    for _, group in df.groupby(["model", "priority_class"], observed=True):
        sampled.append(group.sample(n=min(len(group), limit), random_state=42))
    return pd.concat(sampled, ignore_index=True) if sampled else df.iloc[0:0].copy()


def _aggregate_evaluation(evaluation_dir, models, chunksize=50000, sample_per_group=4000):
    summary_parts, tier_parts, sample_parts, round_parts, connection_parts = [], [], [], [], []
    for model in models:
        for chunk in _read_chunks(evaluation_dir, model, chunksize):
            for col in [
                "device_battery_before_j", "device_battery_after_j", "device_battery_ratio",
                "handover_executed", "chosen_rssi_dbm", "RSSI_dBm", "distance_to_bs", "distance_to_bs_m",
            ]:
                if col not in chunk.columns:
                    chunk[col] = np.nan
            _coerce_numeric(chunk, [
                "device_battery_before_j", "device_battery_after_j", "device_battery_ratio",
                "handover_executed", "chosen_rssi_dbm", "RSSI_dBm", "distance_to_bs", "distance_to_bs_m",
            ])

            grouped = chunk.groupby(["model", "priority_class"], observed=True)
            part = grouped[NUMERIC_MEAN_COLUMNS + RATE_COLUMNS].sum(min_count=1)
            part["decisions"] = grouped.size()
            summary_parts.append(part.reset_index())

            tier_parts.append(
                chunk.groupby(["model", "priority_class", "allocated_tier"], observed=True)
                .size().reset_index(name="count")
            )

            connection_source = None
            for col in ("selected_server_type", "connected_bs", "allocated_server", "selected_server_id"):
                if col in chunk.columns:
                    candidate = chunk[col].astype(str).replace({"nan": "", "None": ""})
                    if candidate.str.len().sum() > 0:
                        connection_source = candidate
                        break
            if connection_source is not None:
                conn = chunk[["model", "priority_class"]].copy()
                conn["connection_type"] = connection_source.map(_normalize_connection_type)
                connection_parts.append(
                    conn.groupby(["model", "priority_class", "connection_type"], observed=True)
                    .size().reset_index(name="count")
                )

            if "round" in chunk.columns and chunk["round"].notna().any():
                round_data = chunk.dropna(subset=["round"]).copy()
                round_data["round"] = round_data["round"].astype(int)
                round_data["device_battery_after_j"] = round_data["device_battery_after_j"].fillna(round_data["battery_remaining_j"])
                round_data["device_battery_before_j"] = round_data["device_battery_before_j"].fillna(round_data["device_battery_after_j"])
                round_data["battery_drain_j"] = (round_data["device_battery_before_j"] - round_data["device_battery_after_j"]).clip(lower=0.0)
                round_data["chosen_rssi_dbm"] = round_data["chosen_rssi_dbm"].fillna(round_data["RSSI_dBm"])
                round_data["distance_to_bs_m"] = round_data["distance_to_bs_m"].fillna(round_data["distance_to_bs"])
                round_parts.append(
                    round_data.groupby(["model", "priority_class", "round"], observed=True)
                    .agg(
                        delay_sum=("delay_ms", "sum"),
                        delay_count=("delay_ms", "count"),
                        battery_sum=("battery_remaining_j", "sum"),
                        battery_count=("battery_remaining_j", "count"),
                        device_battery_after_sum=("device_battery_after_j", "sum"),
                        device_battery_after_count=("device_battery_after_j", "count"),
                        device_battery_ratio_sum=("device_battery_ratio", "sum"),
                        device_battery_ratio_count=("device_battery_ratio", "count"),
                        battery_drain_sum=("battery_drain_j", "sum"),
                        battery_drain_count=("battery_drain_j", "count"),
                        handover_sum=("handover_executed", "sum"),
                        handover_count=("handover_executed", "count"),
                        handover_failure_sum=("handover_failure_flag", "sum"),
                        handover_failure_count=("handover_failure_flag", "count"),
                        rssi_sum=("chosen_rssi_dbm", "sum"),
                        rssi_count=("chosen_rssi_dbm", "count"),
                        distance_sum=("distance_to_bs_m", "sum"),
                        distance_count=("distance_to_bs_m", "count"),
                    )
                    .reset_index()
                )

            sample_cols = [col for col in SAMPLE_COLUMNS if col in chunk.columns]
            value_cols = [c for c in sample_cols if c not in {"model", "priority_class"}]
            reduced = chunk[sample_cols].dropna(how="all", subset=value_cols)
            if not reduced.empty:
                sample_parts.append(_sample_by_group(reduced, sample_per_group, per_chunk=True))

    if not summary_parts:
        raise FileNotFoundError(f"No offloading result rows found under {evaluation_dir}")

    raw_summary = pd.concat(summary_parts, ignore_index=True)
    sum_cols = NUMERIC_MEAN_COLUMNS + RATE_COLUMNS + ["decisions"]
    summary = raw_summary.groupby(["model", "priority_class"], observed=True)[sum_cols].sum(min_count=1).reset_index()
    for col in NUMERIC_MEAN_COLUMNS:
        summary[f"mean_{col}"] = summary[col] / summary["decisions"].replace(0, np.nan)
    for col in RATE_COLUMNS:
        summary[f"{col}_rate"] = 100.0 * summary[col] / summary["decisions"].replace(0, np.nan)
    summary["model_label"] = summary["model"].map(_display_model)
    summary["priority_class"] = pd.Categorical(summary["priority_class"], PRIORITY_ORDER, ordered=True)
    summary = summary.sort_values(["priority_class", "model"])

    if tier_parts:
        tier_counts = pd.concat(tier_parts, ignore_index=True)
        tier_counts = tier_counts.groupby(["model", "priority_class", "allocated_tier"], observed=True)["count"].sum().reset_index()
        totals = tier_counts.groupby(["model", "priority_class"], observed=True)["count"].transform("sum")
        tier_counts["percentage"] = 100.0 * tier_counts["count"] / totals.replace(0, np.nan)
        tier_counts["model_label"] = tier_counts["model"].map(_display_model)
    else:
        tier_counts = pd.DataFrame(columns=["model", "priority_class", "allocated_tier", "count", "percentage", "model_label"])

    if connection_parts:
        connection_counts = pd.concat(connection_parts, ignore_index=True)
        connection_counts = connection_counts.groupby(["model", "priority_class", "connection_type"], observed=True)["count"].sum().reset_index()
        totals = connection_counts.groupby(["model", "priority_class"], observed=True)["count"].transform("sum")
        connection_counts["percentage"] = 100.0 * connection_counts["count"] / totals.replace(0, np.nan)
        connection_counts["model_label"] = connection_counts["model"].map(_display_model)
    else:
        connection_counts = pd.DataFrame(columns=["model", "priority_class", "connection_type", "count", "percentage", "model_label"])

    if sample_parts:
        samples = _sample_by_group(pd.concat(sample_parts, ignore_index=True), sample_per_group)
        samples["model_label"] = samples["model"].map(_display_model)
        samples["priority_class"] = pd.Categorical(samples["priority_class"], PRIORITY_ORDER, ordered=True)
    else:
        samples = pd.DataFrame(columns=SAMPLE_COLUMNS + ["model_label"])

    if round_parts:
        round_summary = pd.concat(round_parts, ignore_index=True)
        round_summary = round_summary.groupby(["model", "priority_class", "round"], observed=True).sum(min_count=1).reset_index()
        round_summary["mean_delay_ms"] = round_summary["delay_sum"] / round_summary["delay_count"].replace(0, np.nan)
        round_summary["mean_battery_remaining_j"] = round_summary["battery_sum"] / round_summary["battery_count"].replace(0, np.nan)
        round_summary["mean_device_battery_after_j"] = round_summary["device_battery_after_sum"] / round_summary["device_battery_after_count"].replace(0, np.nan)
        round_summary["mean_device_battery_ratio"] = round_summary["device_battery_ratio_sum"] / round_summary["device_battery_ratio_count"].replace(0, np.nan)
        round_summary["mean_battery_drain_j"] = round_summary["battery_drain_sum"] / round_summary["battery_drain_count"].replace(0, np.nan)
        round_summary["handover_rate"] = 100.0 * round_summary["handover_sum"] / round_summary["handover_count"].replace(0, np.nan)
        round_summary["handover_failure_rate"] = 100.0 * round_summary["handover_failure_sum"] / round_summary["handover_failure_count"].replace(0, np.nan)
        round_summary["mean_chosen_rssi_dbm"] = round_summary["rssi_sum"] / round_summary["rssi_count"].replace(0, np.nan)
        round_summary["mean_distance_to_bs_m"] = round_summary["distance_sum"] / round_summary["distance_count"].replace(0, np.nan)
        round_summary["model_label"] = round_summary["model"].map(_display_model)
        round_summary["priority_class"] = pd.Categorical(round_summary["priority_class"], PRIORITY_ORDER, ordered=True)
        round_summary = round_summary.sort_values(["priority_class", "model", "round"])
    else:
        round_summary = pd.DataFrame(columns=[
            "model", "priority_class", "round", "mean_delay_ms", "mean_battery_remaining_j",
            "mean_device_battery_after_j", "mean_device_battery_ratio", "mean_battery_drain_j",
            "handover_rate", "handover_failure_rate", "mean_chosen_rssi_dbm", "mean_distance_to_bs_m", "model_label",
        ])
    return summary, tier_counts, samples, round_summary, connection_counts

def _ordered_labels(models):
    return [_display_model(m) for m in models]


def _priority_axes(figsize=(13, 4.2)):
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=False)
    for ax, priority in zip(axes, PRIORITY_ORDER):
        ax.set_title(priority)
        ax.grid(axis="y", alpha=0.25)
    return fig, axes


def _save(fig, out_path, dpi):
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _finite_max(values, default=1.0):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.max()) if len(arr) else default


def _plot_priority_bar(summary, models, metric, ylabel, out_path, dpi, percent=False):
    if metric not in summary.columns or summary[metric].dropna().empty:
        return False
    fig, axes = _priority_axes()
    labels = _ordered_labels(models)
    palette = sns.color_palette("Set2", n_colors=max(len(labels), 1))
    for ax, priority in zip(axes, PRIORITY_ORDER):
        data = summary[summary["priority_class"].astype(str) == priority].set_index("model")
        values = [data.loc[m, metric] if m in data.index else np.nan for m in models]
        ax.bar(labels, values, color=palette, edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Model")
        ax.tick_params(axis="x", labelrotation=25)
        if percent:
            ax.set_ylim(0, max(100.0, _finite_max(values) * 1.15))
        for label in ax.get_xticklabels():
            label.set_ha("right")
    axes[0].set_ylabel(ylabel)
    _save(fig, out_path, dpi)
    return True


def _plot_priority_box(samples, models, metric, ylabel, out_path, dpi):
    if samples.empty or metric not in samples.columns or samples[metric].dropna().empty:
        return False
    fig, axes = _priority_axes()
    order = _ordered_labels(models)
    palette = sns.color_palette("Set2", n_colors=max(len(order), 1))
    for ax, priority in zip(axes, PRIORITY_ORDER):
        data = samples[samples["priority_class"].astype(str) == priority]
        if data.empty:
            ax.set_axis_off()
            continue
        sns.boxplot(data=data, x="model_label", y=metric, hue="model_label", order=order, hue_order=order, ax=ax, palette=palette, showfliers=False, linewidth=0.8, legend=False)
        ax.set_xlabel("Model")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelrotation=25)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    axes[0].set_ylabel(ylabel)
    _save(fig, out_path, dpi)
    return True



def _plot_priority_round_lines(round_summary, models, metric, ylabel, out_path, dpi):
    if round_summary.empty or metric not in round_summary.columns or round_summary[metric].dropna().empty:
        return False
    fig, axes = _priority_axes(figsize=(13.5, 4.5))
    palette = sns.color_palette("Set2", n_colors=max(len(models), 1))
    for ax, priority in zip(axes, PRIORITY_ORDER):
        subset = round_summary[round_summary["priority_class"].astype(str) == priority]
        for model, color in zip(models, palette):
            line = subset[subset["model"] == model].sort_values("round")
            if line.empty:
                continue
            ax.plot(line["round"], line[metric], label=_display_model(model), linewidth=1.7, color=color)
        ax.set_xlabel("Round")
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _save(fig, out_path, dpi)
    return True
def _plot_priority_tiers(tier_counts, models, out_path, dpi):
    if tier_counts.empty:
        return False
    fig, axes = _priority_axes(figsize=(13.5, 4.8))
    labels = _ordered_labels(models)
    colors = sns.color_palette("tab10", n_colors=len(TIER_ORDER))
    for ax, priority in zip(axes, PRIORITY_ORDER):
        data = tier_counts[tier_counts["priority_class"].astype(str) == priority]
        bottom = np.zeros(len(models))
        for tier in TIER_ORDER:
            tier_data = data[data["allocated_tier"] == tier].set_index("model")
            values = np.array([tier_data.loc[m, "percentage"] if m in tier_data.index else 0.0 for m in models], dtype=float)
            ax.bar(labels, values, bottom=bottom, label=tier, color=TIER_COLORS[tier], edgecolor="white", linewidth=0.4)
            bottom += values
        ax.set_ylim(0, 100)
        ax.set_xlabel("Model")
        ax.tick_params(axis="x", labelrotation=25)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    axes[0].set_ylabel("Tier selection (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _save(fig, out_path, dpi)
    return True



def _plot_priority_connection_distribution(connection_counts, models, out_path, dpi):
    if connection_counts.empty:
        return False
    # Only plot/legend connection types that actually have rows in this
    # data -- CONNECTION_ORDER is a fixed superset, but a type with zero
    # occurrences anywhere (e.g. Metro unused by this model) shouldn't
    # still take up a legend entry.
    active_types = [c for c in CONNECTION_ORDER if c in set(connection_counts["connection_type"])]
    if not active_types:
        return False
    fig, axes = _priority_axes(figsize=(13.5, 4.8))
    labels = _ordered_labels(models)
    for ax, priority in zip(axes, PRIORITY_ORDER):
        data = connection_counts[connection_counts["priority_class"].astype(str) == priority]
        bottom = np.zeros(len(models))
        for connection_type in active_types:
            conn_data = data[data["connection_type"] == connection_type].set_index("model")
            values = np.array([conn_data.loc[m, "percentage"] if m in conn_data.index else 0.0 for m in models], dtype=float)
            ax.bar(labels, values, bottom=bottom, label=connection_type, color=TIER_COLORS.get(connection_type, TIER_COLORS["OTHER"]), edgecolor="white", linewidth=0.4)
            bottom += values
        ax.set_ylim(0, 100)
        ax.set_xlabel("Model")
        ax.tick_params(axis="x", labelrotation=25)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    axes[0].set_ylabel("Connection share (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _save(fig, out_path, dpi)
    return True
def _read_decision_quality(evaluation_dir, models, sample_per_group=4000):
    parts = []
    for model in models:
        df = None
        last_exc = None
        for path in _decision_quality_paths(evaluation_dir, model):
            if not path.is_file():
                continue
            try:
                df = pd.read_csv(path, sep=";", usecols=lambda col: col in DECISION_QUALITY_COLUMNS, low_memory=False)
                break
            except OSError as exc:
                last_exc = exc
                continue
        if df is None:
            if last_exc is not None:
                print(f"[PLOT] Skipped unreadable decision-quality CSV for {model}: {last_exc}", flush=True)
            continue
        if df.empty:
            continue
        df["model"] = model
        df["model_label"] = _display_model(model)
        for col in [
            "chosen_rssi_dbm", "oracle_rssi_dbm", "regret_sig_norm", "speed_norm",
            "distance_m", "handover_flag", "pingpong_flag", "target_rssi_dbm",
            "target_rssi_gain_db", "best_available_rssi_dbm", "chosen_cpu_util",
            "chosen_mem_util", "oracle_cpu_util", "oracle_mem_util", "load_regret", "q_margin",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if len(df) > sample_per_group:
            df = df.sample(n=sample_per_group, random_state=42)
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _write_decision_quality_summary(decision_quality, out_path, models):
    rows = []
    for model in models:
        data = decision_quality[decision_quality["model"] == model] if not decision_quality.empty else pd.DataFrame()
        if data.empty:
            rows.append({"model": model, "model_label": _display_model(model), "decisions": 0})
            continue
        regret = pd.to_numeric(data["regret_sig_norm"] if "regret_sig_norm" in data.columns else pd.Series(np.nan, index=data.index), errors="coerce")
        chosen = (data["chosen_bs"] if "chosen_bs" in data.columns else pd.Series("", index=data.index)).astype(str)
        oracle = (data["oracle_bs"] if "oracle_bs" in data.columns else pd.Series("", index=data.index)).astype(str)
        handover = pd.to_numeric(data["handover_flag"] if "handover_flag" in data.columns else pd.Series(0.0, index=data.index), errors="coerce").fillna(0.0)
        gain = pd.to_numeric(data["target_rssi_gain_db"] if "target_rssi_gain_db" in data.columns else pd.Series(np.nan, index=data.index), errors="coerce")
        handover_gain = gain[handover > 0]
        rows.append({
            "model": model,
            "model_label": _display_model(model),
            "decisions": int(len(data)),
            "oracle_match_rate": 100.0 * float((chosen == oracle).mean()) if len(data) else np.nan,
            "mean_rssi_regret_db": float(regret.mean()) if regret.notna().any() else np.nan,
            "p95_rssi_regret_db": float(regret.quantile(0.95)) if regret.notna().any() else np.nan,
            "handover_count": int((handover > 0).sum()),
            "mean_handover_target_gain_db": float(handover_gain.mean()) if handover_gain.notna().any() else np.nan,
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(out_path, index=False)
    return summary


def _plot_rssi_regret_cdf(decision_quality, models, out_path, dpi):
    if decision_quality.empty or "regret_sig_norm" not in decision_quality.columns:
        return False
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    palette = sns.color_palette("Set2", n_colors=max(len(models), 1))
    created = False
    for model, color in zip(models, palette):
        values = pd.to_numeric(decision_quality.loc[decision_quality["model"] == model, "regret_sig_norm"], errors="coerce").dropna().to_numpy()
        if values.size == 0:
            continue
        values = np.sort(values)
        y = np.arange(1, values.size + 1) / values.size
        ax.plot(values, y, label=_display_model(model), linewidth=1.8, color=color)
        created = True
    if not created:
        plt.close(fig)
        return False
    ax.set_xlabel("RSSI regret vs oracle AP (dB)")
    ax.set_ylabel("CDF")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, out_path, dpi)
    return True


def _plot_chosen_vs_oracle_rssi(decision_quality, models, out_path, dpi):
    needed = {"chosen_rssi_dbm", "oracle_rssi_dbm"}
    if decision_quality.empty or not needed.issubset(decision_quality.columns):
        return False
    cols = min(3, max(1, len(models)))
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.8 * rows), squeeze=False)
    all_vals = pd.concat([
        pd.to_numeric(decision_quality["chosen_rssi_dbm"], errors="coerce"),
        pd.to_numeric(decision_quality["oracle_rssi_dbm"], errors="coerce"),
    ]).dropna()
    if all_vals.empty:
        plt.close(fig)
        return False
    lo = float(all_vals.quantile(0.01)) - 1.0
    hi = float(all_vals.quantile(0.99)) + 1.0
    created = False
    for ax, model in zip(axes.ravel(), models):
        data = decision_quality[decision_quality["model"] == model].copy()
        data["chosen_rssi_dbm"] = pd.to_numeric(data["chosen_rssi_dbm"], errors="coerce")
        data["oracle_rssi_dbm"] = pd.to_numeric(data["oracle_rssi_dbm"], errors="coerce")
        data = data.dropna(subset=["chosen_rssi_dbm", "oracle_rssi_dbm"])
        if data.empty:
            ax.set_axis_off()
            continue
        ax.scatter(data["oracle_rssi_dbm"], data["chosen_rssi_dbm"], s=7, alpha=0.22, linewidths=0)
        ax.plot([lo, hi], [lo, hi], color="#111827", linewidth=1.0, linestyle="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(_display_model(model))
        ax.grid(alpha=0.25)
        created = True
    for ax in axes.ravel()[len(models):]:
        ax.set_axis_off()
    if not created:
        plt.close(fig)
        return False
    for ax in axes[-1, :]:
        if ax.has_data():
            ax.set_xlabel("Oracle AP RSSI (dBm)")
    for ax in axes[:, 0]:
        if ax.has_data():
            ax.set_ylabel("Chosen AP RSSI (dBm)")
    _save(fig, out_path, dpi)
    return True


def _plot_handover_rssi_gain(decision_quality, models, out_path, dpi):
    if decision_quality.empty or "target_rssi_gain_db" not in decision_quality.columns:
        return False
    data = decision_quality.copy()
    data["target_rssi_gain_db"] = pd.to_numeric(data["target_rssi_gain_db"], errors="coerce")
    if "handover_flag" in data.columns:
        data["handover_flag"] = pd.to_numeric(data["handover_flag"], errors="coerce").fillna(0.0)
        data = data[data["handover_flag"] > 0]
    data = data.dropna(subset=["target_rssi_gain_db"])
    if data.empty:
        return False
    order = _ordered_labels(models)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sns.boxplot(data=data, x="model_label", y="target_rssi_gain_db", order=order, hue="model_label", hue_order=order, palette="Set2", showfliers=False, linewidth=0.8, legend=False, ax=ax)
    ax.axhline(0.0, color="#111827", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Model")
    ax.set_ylabel("Target RSSI gain over previous AP (dB)")
    ax.tick_params(axis="x", labelrotation=25)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out_path, dpi)
    return True

def _plot_objective_violations(summary, models, out_path, dpi):
    metrics = [
        ("rule_mask_violation_rate", "Rule mask"),
        ("mmtc_mec_reserved_flag_rate", "mMTC MEC reservation"),
        ("embb_edge_over_threshold_flag_rate", "eMBB edge threshold"),
    ]
    metrics = [(col, label) for col, label in metrics if col in summary.columns and summary[col].notna().any()]
    if not metrics:
        return False
    fig, axes = _priority_axes(figsize=(13.5, 4.8))
    labels = _ordered_labels(models)
    width = 0.8 / max(len(metrics), 1)
    offsets = np.linspace(-0.4 + width / 2, 0.4 - width / 2, len(metrics))
    colors = sns.color_palette("Set1", n_colors=len(metrics))
    for ax, priority in zip(axes, PRIORITY_ORDER):
        data = summary[summary["priority_class"].astype(str) == priority].set_index("model")
        x = np.arange(len(models))
        for (metric, label), offset, color in zip(metrics, offsets, colors):
            values = [data.loc[m, metric] if m in data.index else np.nan for m in models]
            ax.bar(x + offset, values, width=width, label=label, color=color, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylim(0, 100)
        ax.set_xlabel("Model")
    axes[0].set_ylabel("Violation rate (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _save(fig, out_path, dpi)
    return True


def _read_training_log(path):
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "priority_class" not in df.columns and "priority" in df.columns:
        df["priority_class"] = df["priority"].map(_normalize_priority)
    elif "priority_class" in df.columns:
        df["priority_class"] = df["priority_class"].map(_normalize_priority)
    else:
        df["priority_class"] = np.nan
    return df


def _plot_reward_convergence(exploration_dir, models, out_path, dpi):
    parts = []
    for model in models:
        df = _read_training_log(Path(exploration_dir) / model / f"{model}_reward_log.csv")
        if df.empty or "round" not in df.columns or "reward" not in df.columns:
            continue
        df = df[["round", "reward", "priority_class"]].copy()
        df["model"] = model
        df["model_label"] = _display_model(model)
        df["round"] = pd.to_numeric(df["round"], errors="coerce")
        df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
        parts.append(df.dropna(subset=["round", "reward", "priority_class"]))
    if not parts:
        return False
    data = pd.concat(parts, ignore_index=True)
    data = data.groupby(["model", "model_label", "priority_class", "round"], observed=True)["reward"].mean().reset_index()
    data["rolling_reward"] = (
        data.sort_values("round")
        .groupby(["model", "priority_class"], observed=True)["reward"]
        .transform(lambda s: s.rolling(window=25, min_periods=1).mean())
    )
    fig, axes = _priority_axes(figsize=(13.5, 4.5))
    for ax, priority in zip(axes, PRIORITY_ORDER):
        subset = data[data["priority_class"].astype(str) == priority]
        for model in models:
            line = subset[subset["model"] == model]
            if not line.empty:
                ax.plot(line["round"], line["rolling_reward"], label=_display_model(model), linewidth=1.6)
        ax.set_xlabel("Training round")
    axes[0].set_ylabel("Rolling mean reward")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _save(fig, out_path, dpi)
    return True


def _plot_epsilon_decay(exploration_dir, models, out_path, dpi):
    parts = []
    for model in models:
        path = Path(exploration_dir) / model / f"{model}_epsilon_decay.csv"
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if "round" not in df.columns or "epsilon" not in df.columns:
            continue
        df = df[["round", "epsilon"]].copy()
        df["model"] = model
        parts.append(df)
    if not parts:
        return False
    data = pd.concat(parts, ignore_index=True)
    data["round"] = pd.to_numeric(data["round"], errors="coerce")
    data["epsilon"] = pd.to_numeric(data["epsilon"], errors="coerce")
    data = data.dropna(subset=["round", "epsilon"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for model in models:
        line = data[data["model"] == model]
        if not line.empty:
            ax.plot(line["round"], line["epsilon"], label=_display_model(model), linewidth=1.8)
    ax.set_xlabel("Training round")
    ax.set_ylabel("Exploration rate")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, out_path, dpi)
    return True


TASK_TYPE_LABELS = {
    "URLLC": "Task type: URLLC - latency-critical social data",
    "mMTC": "Task type: mMTC - battery-sensitive massive sensing data",
    "eMBB": "Task type: eMBB - compute-intensive broadband data",
}

REPORT_METRICS = [
    ("mean_reward", "Average reward", "higher", "RL objective score; higher is better."),
    ("mean_delay_ms", "Average delay (ms)", "lower", "End-to-end task delay; lower is better."),
    ("deadline_missed_rate", "Deadline miss rate (%)", "lower", "Share of tasks missing deadline; lower is better."),
    ("mean_battery_remaining_j", "Battery remaining (J)", "higher", "Residual device battery after decisions; higher is better."),
    ("mean_device_energy_j", "Device energy (J)", "lower", "Communication plus local-compute energy; lower is better."),
    ("mean_processing_delay_ms", "Processing delay (ms)", "lower", "Compute-service delay after placement; lower is better."),
    ("mobility_violation_rate", "Mobility violation rate (%)", "lower", "Failures caused by mobility/contact constraints; lower is better."),
    ("completion_before_exit_rate", "Completion before exit (%)", "higher", "Tasks completed before contact expiry; higher is better."),
    ("rule_mask_violation_rate", "Rule-mask violation (%)", "lower", "Invalid or policy-disallowed action rate; lower is better."),
    ("mean_valid_count", "Valid action count", "higher", "Mean feasible action count exposed to the policy; higher is better."),
    ("mean_cost", "Average cost", "lower", "Offloading and resource cost; lower is better."),
]


def _fmt_report_value(value):
    if pd.isna(value):
        return "-"
    value = float(value)
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _best_worst_positions(values, direction):
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if finite.sum() < 2:
        return None, None
    finite_values = arr[finite]
    if np.nanmax(finite_values) == np.nanmin(finite_values):
        return None, None
    if direction == "higher":
        best_value = np.nanmax(finite_values)
        worst_value = np.nanmin(finite_values)
    else:
        best_value = np.nanmin(finite_values)
        worst_value = np.nanmax(finite_values)
    best = int(np.where(arr == best_value)[0][0])
    worst = int(np.where(arr == worst_value)[0][0])
    return best, worst


def _write_model_comparison_pdf_matplotlib(summary, out_path, models=None):
    if not HAS_PLOTTING:
        raise RuntimeError("PDF report requires either ReportLab or Matplotlib.")
    from matplotlib.backends.backend_pdf import PdfPages

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    models = models or [m for m in MODEL_ORDER if m in set(summary["model"].astype(str))]
    labels = [_display_model(m) for m in models]
    best_green = "#d9ead3"
    worst_red = "#f4cccc"
    header_fill = "#1f2937"
    alt_fill = "#f9fafb"

    with PdfPages(out_path) as pdf:
        for priority in PRIORITY_ORDER:
            task_summary = summary[summary["priority_class"].astype(str) == priority].set_index("model")
            rows = []
            cell_colors = []
            header = ["Metric", "Direction", *labels, "Comparison basis"]
            rows.append(header)
            cell_colors.append([header_fill] * len(header))

            for metric, metric_label, direction, basis in REPORT_METRICS:
                if metric not in summary.columns:
                    continue
                values = [task_summary.loc[m, metric] if m in task_summary.index else np.nan for m in models]
                rows.append([metric_label, "Higher" if direction == "higher" else "Lower", *[_fmt_report_value(v) for v in values], basis])
                color_row = ["white" if len(rows) % 2 else alt_fill] * len(header)
                best, worst = _best_worst_positions(values, direction)
                if best is not None:
                    color_row[2 + best] = best_green
                if worst is not None and worst != best:
                    color_row[2 + worst] = worst_red
                cell_colors.append(color_row)

            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            ax.axis("off")
            ax.set_title("Model Comparison Report\n" + TASK_TYPE_LABELS.get(priority, f"Task type: {priority}"), fontsize=13, weight="bold", pad=18)
            ax.text(0.5, 0.965, "Green marks the best model for each metric; red marks the worst. No plots are embedded in this report.", ha="center", va="top", fontsize=8, color="#4b5563", transform=ax.transAxes)
            col_widths = [0.18, 0.08] + [0.09 for _ in models] + [0.32]
            table = ax.table(cellText=rows, cellColours=cell_colors, colWidths=col_widths, loc="center", cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1, 1.55)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor("#d1d5db")
                cell.set_linewidth(0.35)
                if row == 0:
                    cell.get_text().set_color("white")
                    cell.get_text().set_weight("bold")
                if col in {0, len(header) - 1} and row > 0:
                    cell.get_text().set_ha("left")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return out_path
def write_model_comparison_pdf(summary, out_path, models=None):
    """Write a table-only model comparison PDF with best/worst highlighting."""
    try:
        from reportlab.lib import colors  # type: ignore[reportMissingImports,reportMissingModuleSource]
        from reportlab.lib.enums import TA_CENTER  # type: ignore[reportMissingImports,reportMissingModuleSource]
        from reportlab.lib.pagesizes import A4, landscape  # type: ignore[reportMissingImports,reportMissingModuleSource]
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # type: ignore[reportMissingImports,reportMissingModuleSource]
        from reportlab.lib.units import mm  # type: ignore[reportMissingImports,reportMissingModuleSource]
        from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # type: ignore[reportMissingImports,reportMissingModuleSource]
    except ModuleNotFoundError:
        return _write_model_comparison_pdf_matplotlib(summary, out_path, models=models)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    models = models or [m for m in MODEL_ORDER if m in set(summary["model"].astype(str))]
    labels = [_display_model(m) for m in models]

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], alignment=TA_CENTER, fontSize=16, leading=20, spaceAfter=8)
    subtitle_style = ParagraphStyle("ReportSubtitle", parent=styles["Normal"], alignment=TA_CENTER, fontSize=9, textColor=colors.HexColor("#4b5563"), spaceAfter=14)
    heading_style = ParagraphStyle("TaskHeading", parent=styles["Heading2"], fontSize=12, leading=15, textColor=colors.HexColor("#111827"), spaceBefore=4, spaceAfter=6)
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.5, leading=11)

    doc = SimpleDocTemplate(
        str(out_path), pagesize=landscape(A4), rightMargin=12 * mm, leftMargin=12 * mm,
        topMargin=11 * mm, bottomMargin=11 * mm,
    )
    story = [
        Paragraph("Model Comparison Report", title_style),
        Paragraph("Table-only comparison of scheduler metrics grouped by task type. Green marks the best model for a metric; red marks the worst.", subtitle_style),
    ]

    best_green = colors.HexColor("#d9ead3")
    worst_red = colors.HexColor("#f4cccc")
    header_fill = colors.HexColor("#1f2937")
    grid_color = colors.HexColor("#d1d5db")

    for idx, priority in enumerate(PRIORITY_ORDER):
        if idx:
            story.append(PageBreak())
        story.append(Paragraph(TASK_TYPE_LABELS.get(priority, f"Task type: {priority}"), heading_style))
        task_summary = summary[summary["priority_class"].astype(str) == priority].set_index("model")
        table_data = [["Metric", "Direction", *labels, "Comparison basis"]]
        row_styles = []

        for metric, metric_label, direction, basis in REPORT_METRICS:
            if metric not in summary.columns:
                continue
            values = [task_summary.loc[m, metric] if m in task_summary.index else np.nan for m in models]
            row_index = len(table_data)
            table_data.append([metric_label, "Higher" if direction == "higher" else "Lower", *[_fmt_report_value(v) for v in values], Paragraph(basis, body_style)])
            best, worst = _best_worst_positions(values, direction)
            if best is not None:
                row_styles.append(("BACKGROUND", (2 + best, row_index), (2 + best, row_index), best_green))
            if worst is not None and worst != best:
                row_styles.append(("BACKGROUND", (2 + worst, row_index), (2 + worst, row_index), worst_red))

        col_widths = [42 * mm, 22 * mm] + [22 * mm for _ in models] + [74 * mm]
        table = Table(table_data, colWidths=col_widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), header_fill),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEADING", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.35, grid_color),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (-2, -1), "CENTER"),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
            *row_styles,
        ]))
        story.append(table)
        story.append(Spacer(1, 5 * mm))

    doc.build(story)
    return out_path
def write_model_comparison_summary(root, run_models=None, logger=print):
    root = Path(root)
    evaluation_dir = root / "offloading" if (root / "offloading").is_dir() else root
    models = _discover_models(evaluation_dir, run_models)
    if not models:
        if logger:
            logger(f"No model comparison CSVs found under {evaluation_dir}")
        return None
    summary, tier_counts, _, _, _ = _aggregate_evaluation(evaluation_dir, models, chunksize=50000, sample_per_group=1000)
    out_dir = Path("visualization") / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "model_comparison_priority_summary.csv"
    tier_path = out_dir / "model_comparison_tier_priority_summary.csv"
    summary.to_csv(summary_path, index=False)
    tier_counts.to_csv(tier_path, index=False)
    if logger:
        logger(f"Wrote priority comparison summary: {summary_path}")
        logger(f"Wrote priority tier summary: {tier_path}")
    return summary_path


def plot_paper_comparison(
    evaluation_dir="output/evaluation/offloading/", exploration_dir="output/exploration",
    out_dir="visualization/plots", models=None, chunksize=50000,
    sample_per_group=4000, dpi=300, include_training=True,
):
    evaluation_dir = _norm_path(evaluation_dir)
    exploration_dir = _norm_path(exploration_dir)
    out_dir = _norm_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = _discover_models(evaluation_dir, models)
    if not models:
        raise FileNotFoundError(f"No model result CSVs found under {evaluation_dir}")

    summary, tier_counts, samples, round_summary, connection_counts = _aggregate_evaluation(evaluation_dir, models, chunksize, sample_per_group)
    decision_quality = _read_decision_quality(evaluation_dir, models, sample_per_group=sample_per_group)
    summary_path = out_dir / "paper_model_priority_summary.csv"
    tier_path = out_dir / "paper_tier_priority_summary.csv"
    sample_path = out_dir / "paper_sampled_decisions.csv"
    round_path = out_dir / "paper_round_priority_summary.csv"
    connection_path = out_dir / "paper_connection_priority_summary.csv"
    decision_quality_path = out_dir / "paper_decision_quality_summary.csv"
    summary.to_csv(summary_path, index=False)
    tier_counts.to_csv(tier_path, index=False)
    samples.to_csv(sample_path, index=False)
    round_summary.to_csv(round_path, index=False)
    connection_counts.to_csv(connection_path, index=False)
    _write_decision_quality_summary(decision_quality, decision_quality_path, models)

    manifest = []

    if HAS_PLOTTING:
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
        plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#333333", "axes.linewidth": 0.8})

    def add(created, filename, description):
        if created:
            manifest.append({"file": filename, "description": description})

    if HAS_PLOTTING:
        add(_plot_priority_bar(summary, models, "mean_reward", "Average reward", out_dir / "paper_avg_reward_by_priority.png", dpi), "paper_avg_reward_by_priority.png", "Mean reward by model, faceted by traffic priority.")
        add(_plot_priority_round_lines(round_summary, models, "mean_delay_ms", "Delay (ms)", out_dir / "paper_delay_by_round_by_priority.png", dpi), "paper_delay_by_round_by_priority.png", "Mean delay by round and service class.")
        add(_plot_priority_bar(summary, models, "deadline_missed_rate", "Deadline miss rate (%)", out_dir / "paper_deadline_miss_rate_by_priority.png", dpi, percent=True), "paper_deadline_miss_rate_by_priority.png", "Deadline miss rate by priority.")
        add(_plot_priority_round_lines(round_summary, models, "mean_battery_remaining_j", "Remaining energy (J)", out_dir / "paper_remaining_energy_by_round_by_priority.png", dpi), "paper_remaining_energy_by_round_by_priority.png", "Mean remaining battery energy by round and service class.")
        add(_plot_priority_round_lines(round_summary, models, "mean_device_battery_after_j", "Device battery after task (J)", out_dir / "paper_device_battery_by_round_by_priority.png", dpi), "paper_device_battery_by_round_by_priority.png", "Device battery trajectory by round and service class.")
        add(_plot_priority_round_lines(round_summary, models, "mean_battery_drain_j", "Battery drain per task (J)", out_dir / "paper_battery_drain_by_round_by_priority.png", dpi), "paper_battery_drain_by_round_by_priority.png", "Device battery drain by round and service class.")
        add(_plot_priority_bar(summary, models, "mean_device_energy_j", "Device energy (J)", out_dir / "paper_device_energy_by_priority.png", dpi), "paper_device_energy_by_priority.png", "Mean communication plus local-compute device energy.")
        add(_plot_priority_box(samples, models, "processing_delay_ms", "Processing delay (ms)", out_dir / "paper_processing_delay_by_priority.png", dpi), "paper_processing_delay_by_priority.png", "Processing delay distribution by priority.")
        add(_plot_priority_tiers(tier_counts, models, out_dir / "paper_tier_selection_by_priority.png", dpi), "paper_tier_selection_by_priority.png", "100 percent stacked tier selection distribution by priority.")
        add(_plot_priority_connection_distribution(connection_counts, models, out_dir / "paper_connection_distribution_by_priority.png", dpi), "paper_connection_distribution_by_priority.png", "Connection distribution by model and service class.")
        add(_plot_priority_bar(summary, models, "mobility_violation_rate", "Mobility violation rate (%)", out_dir / "paper_mobility_violation_by_priority.png", dpi, percent=True), "paper_mobility_violation_by_priority.png", "Mobility violation rate by priority.")
        add(_plot_priority_round_lines(round_summary, models, "handover_rate", "Handover rate (%)", out_dir / "paper_handover_rate_by_round_by_priority.png", dpi), "paper_handover_rate_by_round_by_priority.png", "Handover rate by round and service class.")
        add(_plot_priority_round_lines(round_summary, models, "handover_failure_rate", "Handover failure rate (%)", out_dir / "paper_handover_failure_by_round_by_priority.png", dpi), "paper_handover_failure_by_round_by_priority.png", "Handover failure rate by round and service class.")
        add(_plot_rssi_regret_cdf(decision_quality, models, out_dir / "paper_rssi_regret_cdf.png", dpi), "paper_rssi_regret_cdf.png", "CDF of RSSI regret between chosen wireless AP and oracle AP; lower is better.")
        add(_plot_chosen_vs_oracle_rssi(decision_quality, models, out_dir / "paper_chosen_vs_oracle_rssi.png", dpi), "paper_chosen_vs_oracle_rssi.png", "Chosen AP RSSI compared with the oracle AP RSSI; points near the diagonal indicate correct handover selection.")
        add(_plot_handover_rssi_gain(decision_quality, models, out_dir / "paper_handover_rssi_gain.png", dpi), "paper_handover_rssi_gain.png", "RSSI gain of the selected handover target over the previous wireless AP.")
        add(_plot_priority_bar(summary, models, "completion_before_exit_rate", "Completion before exit (%)", out_dir / "paper_completion_before_exit_by_priority.png", dpi, percent=True), "paper_completion_before_exit_by_priority.png", "Completion-before-exit rate by priority.")
        add(_plot_objective_violations(summary, models, out_dir / "paper_objective_violation_by_priority.png", dpi), "paper_objective_violation_by_priority.png", "Objective-specific violation rates by priority.")
        add(_plot_priority_bar(summary, models, "mean_valid_count", "Valid actions", out_dir / "paper_valid_actions_by_priority.png", dpi), "paper_valid_actions_by_priority.png", "Mean valid action count by priority.")
        add(_plot_priority_bar(summary, models, "mean_cost", "Cost", out_dir / "paper_cost_by_priority.png", dpi), "paper_cost_by_priority.png", "Mean offloading cost by priority.")

        if include_training:
            add(_plot_reward_convergence(exploration_dir, models, out_dir / "paper_reward_convergence_by_priority.png", dpi), "paper_reward_convergence_by_priority.png", "Training reward convergence, faceted by priority.")
            add(_plot_epsilon_decay(exploration_dir, models, out_dir / "paper_epsilon_decay.png", dpi), "paper_epsilon_decay.png", "Exploration rate decay for trainable models.")

    manifest_path = out_dir / "paper_plot_manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)

    pdf_path = out_dir / "model_comparison_report.pdf"
    try:
        write_model_comparison_pdf(summary, pdf_path, models=models)
    except RuntimeError as exc:
        pdf_path = None
        print(f"PDF report skipped: {exc}")

    return {"out_dir": out_dir, "summary": summary_path, "tier_summary": tier_path, "samples": sample_path, "round_summary": round_path, "connection_summary": connection_path, "decision_quality_summary": decision_quality_path, "manifest": manifest_path, "pdf_report": pdf_path, "plots": [item["file"] for item in manifest]}


def main():
    parser = argparse.ArgumentParser(description="Generate academic scheduler-comparison plots grouped by priority class.")
    parser.add_argument("--evaluation-dir", default="output/evaluation/offloading")
    parser.add_argument("--exploration-dir", default="output/exploration")
    parser.add_argument("--out", default="visualization/plots")
    parser.add_argument("--models", nargs="*", default=None, help="Models to include, e.g. random q_learning dqn ppo a2c")
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--sample-per-group", type=int, default=4000)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    result = plot_paper_comparison(
        evaluation_dir=args.evaluation_dir,
        exploration_dir=args.exploration_dir,
        out_dir=args.out,
        models=args.models,
        chunksize=args.chunksize,
        sample_per_group=args.sample_per_group,
        dpi=args.dpi,
        include_training=not args.skip_training,
    )
    print(f"Saved plot manifest: {result['manifest']}")
    if result.get("pdf_report"):
        print(f"Saved PDF report: {result['pdf_report']}")
    print(f"Saved plots in: {result['out_dir']}")


if __name__ == "__main__":
    main()





















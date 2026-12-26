import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import shared configuration
from plot_config import (
    COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
    FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, GRID_ALPHA, GRID_LINEWIDTH,
    SERVICE_CLASSES, LEGEND_NCOL, LEGEND_FRAMEALPHA, load_model_seeds, RESULTS_PHASE
)

warnings.filterwarnings("ignore")

try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("default")


base_path = Path("output/evaluation/offloading")
models = ACTIVE_MODELS
model_labels = MODEL_ALIASES
priority_order = SERVICE_CLASSES
output_dir = Path("visualization/mobility_radio_plots")
output_dir.mkdir(parents=True, exist_ok=True)

round_bin_size = 50
crowd_bin_size = 50

load_columns = [
    "round",
    "priority_class",
    "class_name",
    "active_devices_this_round",
    "mobility_profile",
    "movement_speed_m_s",
    "vehicle_speed_mps",
    "speed_norm",
    "connected_bs",
    "connected_bs_idx",
    "chosen_bs_idx",
    "oracle_bs_idx",
    "wireless_chosen_bs",
    "wireless_ap",
    "vehicle_position_m",
    "distance_to_bs",
    "distance_to_bs_m",
    "signal_dbm",
    "RSSI_dBm",
    "chosen_rssi_dbm",
    "oracle_rssi_dbm",
    "rssi_regret_db",
    "handover_prev_rssi_dbm",
    "handover_target_bs",
    "handover_target_rssi_dbm",
    "handover_target_rssi_gain_db",
    "handover_best_available_bs",
    "handover_best_available_rssi_dbm",
    "SNR_dB",
    "SINR_dB",
    "Noise_dBm",
    "Interference_dBm",
    "predicted_dwell_time_ms",
    "remaining_dwell_time_ms",
    "handover_flag",
    "handover_executed",
    "handover_delay_ms",
    "handover_interruption_ms",
    "handover_failure",
    "handover_success_flag",
    "handover_failure_flag",
    "handover_reason",
    "handover_trigger_reason",
    "pingpong_handover_flag",
    "bs_residence_time_ms",
    "handover_stability_time_ms",
    "coverage_outage_duration_ms",
    "coverage_outage_flag",
    "completion_before_exit",
    "mobility_induced_violation",
    "mobility_handover_count",
    "mobility_handover_delay_ms",
    "mobility_avg_pos",
    "handover_risk",
    "mobility_violation",
    "bs_ok",
    "Connected",
]

numeric_columns = [
    "round",
    "active_devices_this_round",
    "movement_speed_m_s",
    "vehicle_speed_mps",
    "speed_norm",
    "connected_bs_idx",
    "chosen_bs_idx",
    "oracle_bs_idx",
    "vehicle_position_m",
    "distance_to_bs",
    "distance_to_bs_m",
    "signal_dbm",
    "RSSI_dBm",
    "chosen_rssi_dbm",
    "oracle_rssi_dbm",
    "rssi_regret_db",
    "handover_prev_rssi_dbm",
    "handover_target_rssi_dbm",
    "handover_target_rssi_gain_db",
    "handover_best_available_rssi_dbm",
    "SNR_dB",
    "SINR_dB",
    "Noise_dBm",
    "Interference_dBm",
    "predicted_dwell_time_ms",
    "remaining_dwell_time_ms",
    "handover_flag",
    "handover_executed",
    "handover_delay_ms",
    "handover_interruption_ms",
    "handover_failure",
    "handover_success_flag",
    "handover_failure_flag",
    "pingpong_handover_flag",
    "bs_residence_time_ms",
    "handover_stability_time_ms",
    "coverage_outage_duration_ms",
    "coverage_outage_flag",
    "completion_before_exit",
    "mobility_induced_violation",
    "mobility_handover_count",
    "mobility_handover_delay_ms",
    "mobility_avg_pos",
    "handover_risk",
    "mobility_violation",
    "bs_ok",
    "Connected",
]


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)


def load_model_data() -> dict[str, pd.DataFrame]:
    all_models_data: dict[str, pd.DataFrame] = {}
    print("=" * 100)
    print("MOBILITY/RADIO PLOTTER: Mobility, Wireless AP, and Coverage Analysis")
    print("=" * 100)
    print("\nLoading model data...")

    print(f"  phase: {RESULTS_PHASE} (set SMARTCITY_PLOT_PHASE to change)")
    for model in models:
        try:
            df = load_model_seeds(model, load_columns)   # all seeds, tagged with `seed`
            if df is None or df.empty:
                print(f"  [SKIP] {model}: no data found")
                continue
            if "priority_class" not in df.columns and "class_name" in df.columns:
                df["priority_class"] = df["class_name"]
            elif "priority_class" in df.columns and "class_name" in df.columns:
                df["priority_class"] = df["priority_class"].fillna(df["class_name"])
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df["model"] = model
            df["model_label"] = model_labels.get(model, model)
            df["round_bin"] = ((df["round"] - 1) // round_bin_size) * round_bin_size + 1
            df["crowd_bin"] = (df["active_devices_this_round"] / crowd_bin_size).round() * crowd_bin_size
            if "wireless_ap" in df.columns:
                df["ap_type"] = df["wireless_ap"].astype(str).str.extract(r"^(UAV_BS|MEC)", expand=False)
            else:
                df["ap_type"] = np.nan
            all_models_data[model] = df
            print(f"  [OK] {model}: {len(df):,} tasks")
        except Exception as exc:
            print(f"  [FAIL] {model}: {str(exc)[:100]}")
    return all_models_data


def concat_models(all_models_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not all_models_data:
        return pd.DataFrame()
    return pd.concat(all_models_data.values(), ignore_index=True)


def pct_mean(series: pd.Series) -> float:
    return pd.to_numeric(series, errors="coerce").fillna(0).mean() * 100.0


def create_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\nCreating summary CSV files...")
    metric_aggs = {
        "handover_rate_pct": ("handover_flag", pct_mean),
        "handover_executed_pct": ("handover_executed", pct_mean),
        "handover_success_pct": ("handover_success_flag", pct_mean),
        "handover_failure_pct": ("handover_failure_flag", pct_mean),
        "pingpong_rate_pct": ("pingpong_handover_flag", pct_mean),
        "mobility_violation_pct": ("mobility_violation", pct_mean),
        "mobility_induced_violation_pct": ("mobility_induced_violation", pct_mean),
        "coverage_outage_pct": ("coverage_outage_flag", pct_mean),
        "completion_before_exit_pct": ("completion_before_exit", pct_mean),
        "connected_pct": ("Connected", pct_mean),
        "bs_ok_pct": ("bs_ok", pct_mean),
        "mean_handover_delay_ms": ("handover_delay_ms", "mean"),
        "mean_handover_interruption_ms": ("handover_interruption_ms", "mean"),
        "mean_mobility_handover_delay_ms": ("mobility_handover_delay_ms", "mean"),
        "mean_outage_duration_ms": ("coverage_outage_duration_ms", "mean"),
        "mean_predicted_dwell_ms": ("predicted_dwell_time_ms", "mean"),
        "mean_remaining_dwell_ms": ("remaining_dwell_time_ms", "mean"),
        "mean_distance_to_bs_m": ("distance_to_bs_m", "mean"),
        "mean_rssi_dbm": ("chosen_rssi_dbm", "mean"),
        "mean_oracle_rssi_dbm": ("oracle_rssi_dbm", "mean"),
        "mean_rssi_regret_db": ("rssi_regret_db", "mean"),
        "mean_handover_rssi_gain_db": ("handover_target_rssi_gain_db", "mean"),
        "mean_snr_db": ("SNR_dB", "mean"),
        "mean_sinr_db": ("SINR_dB", "mean"),
        "mean_noise_dbm": ("Noise_dBm", "mean"),
        "mean_interference_dbm": ("Interference_dBm", "mean"),
        "mean_speed_mps": ("vehicle_speed_mps", "mean"),
    }

    available_aggs = {name: spec for name, spec in metric_aggs.items() if spec[0] in df.columns}
    round_summary = (
        df.groupby(["model", "model_label", "priority_class", "round_bin"], observed=True)
        .agg(**available_aggs)
        .reset_index()
    )
    crowd_summary = (
        df.groupby(["model", "model_label", "priority_class", "crowd_bin"], observed=True)
        .agg(**available_aggs)
        .reset_index()
    )

    ap_counts = (
        df[df["ap_type"].isin(["UAV_BS", "MEC"])]
        .groupby(["model", "model_label", "priority_class", "crowd_bin", "ap_type"], observed=True)
        .size()
        .reset_index(name="count")
    )
    if not ap_counts.empty:
        totals = ap_counts.groupby(["model", "priority_class", "crowd_bin"], observed=True)["count"].transform("sum")
        ap_counts["share_pct"] = ap_counts["count"] / totals.replace(0, np.nan) * 100.0

    ap_comp = (
        df[df["ap_type"].isin(["UAV_BS", "MEC"])]
        .groupby(["model", "model_label", "priority_class", "ap_type"], observed=True)
        .agg(
            count=("ap_type", "size"),
            mean_rssi_dbm=("chosen_rssi_dbm", "mean"),
            mean_sinr_db=("SINR_dB", "mean"),
            outage_pct=("coverage_outage_flag", pct_mean),
            mean_distance_to_bs_m=("distance_to_bs_m", "mean"),
            mean_rssi_regret_db=("rssi_regret_db", "mean"),
        )
        .reset_index()
    )

    round_summary.to_csv(output_dir / "mobility_radio_round_summary.csv", index=False)
    crowd_summary.to_csv(output_dir / "mobility_radio_crowd_summary.csv", index=False)
    ap_counts.to_csv(output_dir / "mobility_radio_ap_share_summary.csv", index=False)
    ap_comp.to_csv(output_dir / "mobility_radio_ap_comparison_summary.csv", index=False)
    print("  [DONE] mobility_radio_round_summary.csv")
    print("  [DONE] mobility_radio_crowd_summary.csv")
    print("  [DONE] mobility_radio_ap_share_summary.csv")
    print("  [DONE] mobility_radio_ap_comparison_summary.csv")
    return round_summary, crowd_summary, ap_counts, ap_comp


def plot_priority_lines(summary: pd.DataFrame, x_col: str, y_col: str, ylabel: str, title: str, filename: str) -> None:
    if y_col not in summary.columns:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)
    colors = plt.get_cmap("tab10").colors
    for ax, priority in zip(axes, priority_order):
        subp = summary[summary["priority_class"] == priority]
        for idx, model in enumerate(models):
            sub = subp[subp["model"] == model].sort_values(x_col)
            if sub.empty:
                continue
            ax.plot(
                sub[x_col],
                sub[y_col],
                marker="o",
                lw=1.7,
                ms=4,
                color=colors[idx % len(colors)],
                label=model_labels.get(model, model),
            )
        ax.set_title(priority)
        ax.set_xlabel("Crowd size" if x_col == "crowd_bin" else f"Round bin ({round_bin_size})")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output_dir / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  [DONE] {filename}")


def plot_ap_share(ap_counts: pd.DataFrame) -> None:
    if ap_counts.empty:
        return
    print("\n[SECTION 1] Creating AP share vs crowd plots...")
    for ap_type, label, filename in [
        ("UAV_BS", "UAV-BS AP share (%)", "01_uav_bs_ap_share_vs_crowd.png"),
        ("MEC", "MEC AP share (%)", "02_mec_ap_share_vs_crowd.png"),
    ]:
        sub = ap_counts[ap_counts["ap_type"] == ap_type]
        plot_priority_lines(sub, "crowd_bin", "share_pct", label, f"{label} by priority and model", filename)


def plot_radio_coverage(crowd_summary: pd.DataFrame) -> None:
    print("\n[SECTION 2] Creating radio/coverage plots...")
    plots = [
        ("mean_rssi_dbm", "Mean RSSI (dBm)", "RSSI vs crowd", "03_rssi_vs_crowd.png"),
        ("mean_sinr_db", "Mean SINR (dB)", "SINR vs crowd", "04_sinr_vs_crowd.png"),
        ("mean_snr_db", "Mean SNR (dB)", "SNR vs crowd", "05_snr_vs_crowd.png"),
        ("coverage_outage_pct", "Coverage outage (%)", "Coverage outage vs crowd", "06_coverage_outage_vs_crowd.png"),
        ("mean_outage_duration_ms", "Outage duration (ms)", "Coverage outage duration vs crowd", "07_outage_duration_vs_crowd.png"),
        ("mean_distance_to_bs_m", "Distance to serving BS (m)", "Serving-BS distance vs crowd", "08_distance_to_bs_vs_crowd.png"),
        ("mean_rssi_regret_db", "RSSI regret (dB)", "RSSI regret vs crowd", "09_rssi_regret_vs_crowd.png"),
        ("mean_handover_rssi_gain_db", "Handover RSSI gain (dB)", "Handover RSSI gain vs crowd", "10_handover_rssi_gain_vs_crowd.png"),
        ("mean_noise_dbm", "Noise (dBm)", "Noise vs crowd", "11_noise_vs_crowd.png"),
        ("mean_interference_dbm", "Interference (dBm)", "Interference vs crowd", "12_interference_vs_crowd.png"),
    ]
    for y_col, ylabel, title, filename in plots:
        plot_priority_lines(crowd_summary, "crowd_bin", y_col, ylabel, title, filename)


def plot_mobility(round_summary: pd.DataFrame, crowd_summary: pd.DataFrame) -> None:
    print("\n[SECTION 3] Creating mobility plots...")
    round_plots = [
        ("handover_rate_pct", "Handover rate (%)", "Handover rate by round", "13_handover_rate_by_round.png"),
        ("handover_success_pct", "Handover success (%)", "Handover success by round", "14_handover_success_by_round.png"),
        ("handover_failure_pct", "Handover failure (%)", "Handover failure by round", "15_handover_failure_by_round.png"),
        ("pingpong_rate_pct", "Ping-pong handover (%)", "Ping-pong handover by round", "16_pingpong_handover_by_round.png"),
        ("mean_handover_delay_ms", "Handover delay (ms)", "Handover delay by round", "17_handover_delay_by_round.png"),
        ("mobility_violation_pct", "Mobility violation (%)", "Mobility violation by round", "18_mobility_violation_by_round.png"),
        ("completion_before_exit_pct", "Completion before exit (%)", "Completion before exit by round", "19_completion_before_exit_by_round.png"),
        ("mean_predicted_dwell_ms", "Predicted dwell time (ms)", "Predicted dwell time by round", "20_predicted_dwell_by_round.png"),
        ("mean_remaining_dwell_ms", "Remaining dwell time (ms)", "Remaining dwell time by round", "21_remaining_dwell_by_round.png"),
        ("mean_speed_mps", "Speed (m/s)", "Vehicle speed by round", "22_speed_by_round.png"),
    ]
    for y_col, ylabel, title, filename in round_plots:
        plot_priority_lines(round_summary, "round_bin", y_col, ylabel, title, filename)

    crowd_plots = [
        ("handover_rate_pct", "Handover rate (%)", "Handover rate vs crowd", "23_handover_rate_vs_crowd.png"),
        ("handover_failure_pct", "Handover failure (%)", "Handover failure vs crowd", "24_handover_failure_vs_crowd.png"),
        ("mobility_violation_pct", "Mobility violation (%)", "Mobility violation vs crowd", "25_mobility_violation_vs_crowd.png"),
    ]
    for y_col, ylabel, title, filename in crowd_plots:
        plot_priority_lines(crowd_summary, "crowd_bin", y_col, ylabel, title, filename)


def plot_high_crowd_ap_comparison(df: pd.DataFrame) -> None:
    print("\n[SECTION 4] Creating high-crowd AP comparison plots...")
    sub = df[(df["active_devices_this_round"] >= 250) & (df["ap_type"].isin(["MEC", "UAV_BS"]))].copy()
    if sub.empty:
        return
    summary = (
        sub.groupby(["model", "model_label", "priority_class", "ap_type"], observed=True)
        .agg(
            count=("ap_type", "size"),
            mean_rssi_dbm=("chosen_rssi_dbm", "mean"),
            mean_sinr_db=("SINR_dB", "mean"),
            outage_pct=("coverage_outage_flag", pct_mean),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "mobility_radio_high_crowd_ap_comparison_summary.csv", index=False)

    for metric, ylabel, filename in [
        ("mean_rssi_dbm", "Mean RSSI (dBm)", "26_high_crowd_ap_rssi_comparison.png"),
        ("mean_sinr_db", "Mean SINR (dB)", "27_high_crowd_ap_sinr_comparison.png"),
        ("outage_pct", "Outage rate (%)", "28_high_crowd_ap_outage_comparison.png"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)
        for ax, priority in zip(axes, priority_order):
            sp = summary[summary["priority_class"] == priority]
            present_models = [m for m in models if m in set(sp["model"])]
            x = np.arange(len(present_models))
            width = 0.36
            for ap_type, offset, color, label in [
                ("MEC", -width / 2, "#2563eb", "MEC AP"),
                ("UAV_BS", width / 2, "#16a34a", "UAV-BS AP"),
            ]:
                vals = []
                for model in present_models:
                    hit = sp[(sp["model"] == model) & (sp["ap_type"] == ap_type)]
                    vals.append(float(hit[metric].iloc[0]) if not hit.empty else np.nan)
                ax.bar(x + offset, vals, width=width, color=color, label=label)
            ax.set_title(priority)
            ax.set_xticks(x)
            ax.set_xticklabels([model_labels.get(m, m) for m in present_models], rotation=35, ha="right")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"High-crowd AP comparison: {ylabel}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(output_dir / filename, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"  [DONE] {filename}")


def main() -> None:
    all_models_data = load_model_data()
    df = concat_models(all_models_data)
    if df.empty:
        print("No data loaded. Exiting.")
        return
    round_summary, crowd_summary, ap_counts, _ = create_summaries(df)
    plot_ap_share(ap_counts)
    plot_radio_coverage(crowd_summary)
    plot_mobility(round_summary, crowd_summary)
    plot_high_crowd_ap_comparison(df)
    print("\n" + "=" * 100)
    print(f"Mobility/radio plots and summaries saved to: {output_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()

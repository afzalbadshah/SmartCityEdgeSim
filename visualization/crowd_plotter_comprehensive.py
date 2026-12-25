#!/usr/bin/env python3
"""
CROWD PLOTTER COMPREHENSIVE: Individual plots for all metrics
- Task Allocation
- Tier Utilization
- Delay breakdown (5 types)
- Energy breakdown (5 types)
- Cost breakdown (5 types)

Naming: [metric]_[component]_[service_class]_[tier].png
This groups plots by service class and tier for easy assembly
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from plot_config import (
    COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
    FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, SERVICE_CLASSES, load_model_seeds, RESULTS_PHASE
)

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('default')

ROOT_DIR = Path(__file__).resolve().parents[1]
base_path = ROOT_DIR / "output" / "evaluation" / "offloading"
models = ACTIVE_MODELS
output_dir = ROOT_DIR / "visualization" / "crowd_plots"
output_dir.mkdir(parents=True, exist_ok=True)
service_classes = ['URLLC', 'mMTC', 'eMBB']

print("=" * 120)
print("CROWD PLOTTER COMPREHENSIVE: Individual plots by metric, component, service class, tier")
print("=" * 120)

# Load data
print("\nLoading model data...")
all_models_data = {}
print(f"  phase: {RESULTS_PHASE} (set SMARTCITY_PLOT_PHASE to change)")
for model in models:
    try:
        df = load_model_seeds(model)   # all seeds, tagged with `seed`
        if df is None or df.empty:
            print(f"  [SKIP] {model}: no data found")
            continue
        df['round'] = pd.to_numeric(df['round'], errors='coerce')
        df['active_devices_this_round'] = pd.to_numeric(df['active_devices_this_round'], errors='coerce')
        df['model'] = model
        if 'service_class' in df.columns:
            df['service_class'] = df['service_class'].astype(str).str.strip()
        if 'processing_tier' in df.columns:
            df['processing_tier'] = df['processing_tier'].str.strip().str.upper()
        if 'allocated_tier' in df.columns:
            df['allocated_tier'] = df['allocated_tier'].str.strip().str.upper()
        all_models_data[model] = df
        print(f"  [OK] {model}: {len(df):,} tasks loaded")
    except Exception as e:
        print(f"  [FAIL] {model}: {str(e)[:50]}")

# Prepare binning
combined_df = pd.concat(all_models_data.values(), ignore_index=True)
percentiles = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
crowd_bins_global = combined_df['active_devices_this_round'].quantile(percentiles).values
crowd_percentile_labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']

for model_name, df in all_models_data.items():
    df['crowd_bin'] = pd.cut(
        df['active_devices_this_round'],
        bins=crowd_bins_global,
        labels=crowd_percentile_labels,
        include_lowest=True
    )

# Recreate combined_df after adding crowd_bin column
combined_df = pd.concat(all_models_data.values(), ignore_index=True)

print(f"  Percentile bins: {[int(x) for x in crowd_bins_global]}")

# Tier mapping
tier_names = ['LOCAL_DEVICE', 'MEC', 'UAV_BS', 'CLOUD']
tier_short_names = ['onboard', 'mec', 'uavbs', 'cloud']
tier_colors = ['YlOrRd', 'YlOrRd', 'YlOrRd', 'YlOrRd']

# ============================================================================
# METRICS DEFINITIONS
# ============================================================================

delay_metrics = {
    # Local/onboard work has no wireless propagation; its local path is written
    # separately as prop_onboard_ms. For offloaded tiers, use the total
    # propagation component so wired backhaul is not dropped.
    'propagation': {'default': 'propagation_total_ms', 'LOCAL_DEVICE': 'prop_onboard_ms'},
    'transmission': 'trans_delay_ms',
    'processing': 'proc_delay_ms',
    'queue': 'queue_delay_ms',
    'total': 'e2e_delay_ms'
}


def metric_column_for_tier(metric_spec, tier_name):
    if isinstance(metric_spec, dict):
        return metric_spec.get(tier_name, metric_spec.get('default'))
    return metric_spec

energy_metrics = {
    'communication': 'device_tx_energy_j',
    'processing': 'device_local_compute_energy_j',
    'propulsion': 'device_propulsion_energy_j',
    'operation': 'infra_compute_energy_j',
    'total': 'total_energy_j'
}

cost_metrics = {
    'transmission': 'tx_cost',
    'processing': 'proc_cost',
    'communication': 'communication_cost',
    'propulsion': 'propulsion_cost',
    'total': 'cost'
}

# ============================================================================
# PRE-CALCULATE DEVICE RANGES FOR EACH CROWD BIN (GLOBAL)
# ============================================================================
device_ranges = {}
for idx, crowd_bin in enumerate(crowd_percentile_labels):
    combined_subset = combined_df[combined_df['crowd_bin'] == crowd_bin]
    if len(combined_subset) > 0:
        min_dev = int(combined_subset['active_devices_this_round'].min())
        max_dev = int(combined_subset['active_devices_this_round'].max())
        device_ranges[crowd_bin] = f"{min_dev}-{max_dev}"
    else:
        device_ranges[crowd_bin] = f"Bin{idx}"

# ============================================================================
# HELPER FUNCTION: Generate individual plot
# ============================================================================
def create_individual_plot(metric_pivot, tier_colors_idx, filename, metric_name=''):
    """Create and save individual plot"""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
    fig.patch.set_facecolor('white')

    if metric_pivot.empty or metric_pivot.isna().all().all():
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        sns.heatmap(metric_pivot, annot=True, fmt='.2f', cmap=tier_colors[tier_colors_idx],
                    vmin=0, cbar_kws={'label': ''}, linewidths=0.5, ax=ax)
        ax.set_ylabel('Connected Devices', fontsize=FONTSIZE_AXIS_LABEL)
        ax.set_xlabel('', fontsize=0)
        ax.tick_params(axis='both', labelsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return filename

# ============================================================================
# TASK ALLOCATION PLOTS
# ============================================================================
print("\n[TASK ALLOCATION] Generating individual plots...")

for service_class in service_classes:
    for col_idx, tier_name in enumerate(tier_names):
        tier_short = tier_short_names[col_idx]

        # Collect data for ALL models with CONSISTENT device ranges
        metric_data = {'model': [], 'device_range': [], 'metric_value': []}

        for model in models:
            if model not in all_models_data:
                # Even if model not loaded, add NaN entries with consistent ranges
                for crowd_bin in crowd_percentile_labels:
                    metric_data['model'].append(model)
                    metric_data['device_range'].append(device_ranges[crowd_bin])
                    metric_data['metric_value'].append(0)  # Use 0 instead of NaN for missing models
                continue

            df = all_models_data[model]
            df_class = df[df['service_class'] == service_class]

            for crowd_bin in crowd_percentile_labels:
                subset = df_class[df_class['crowd_bin'] == crowd_bin]

                metric_data['model'].append(model)
                metric_data['device_range'].append(device_ranges[crowd_bin])

                if len(subset) > 0:
                    tier_tasks = len(subset[subset['allocated_tier'] == tier_name])
                    total_tasks = len(subset)
                    allocation_pct = (tier_tasks / total_tasks * 100) if total_tasks > 0 else 0
                    metric_data['metric_value'].append(allocation_pct)
                else:
                    # Use 0 for missing data, not NaN
                    metric_data['metric_value'].append(0)

        metric_df = pd.DataFrame(metric_data)
        metric_pivot = metric_df.pivot_table(index='device_range', columns='model', values='metric_value')
        # Reorder to match model order and fill any missing combinations with 0
        metric_pivot = metric_pivot.reindex(columns=models, fill_value=0)
        # Ensure row order matches device ranges
        metric_pivot = metric_pivot.reindex([device_ranges[cb] for cb in crowd_percentile_labels], fill_value=0)

        filename = f"task_allocation_{service_class.lower()}_{tier_short}.png"
        create_individual_plot(metric_pivot, col_idx, filename, 'allocation %')
        print(f"  [DONE] {filename}")

# ============================================================================
# TIER UTILIZATION PLOTS
# ============================================================================
print("\n[TIER UTILIZATION] Generating individual plots...")

for service_class in service_classes:
    for col_idx, tier_name in enumerate(tier_names):
        tier_short = tier_short_names[col_idx]

        # Collect data for ALL models with CONSISTENT device ranges
        metric_data = {'model': [], 'device_range': [], 'metric_value': []}

        for model in models:
            if model not in all_models_data:
                # Even if model not loaded, add 0 entries with consistent ranges
                for crowd_bin in crowd_percentile_labels:
                    metric_data['model'].append(model)
                    metric_data['device_range'].append(device_ranges[crowd_bin])
                    metric_data['metric_value'].append(0)
                continue

            df = all_models_data[model]
            df_class = df[df['service_class'] == service_class]

            for crowd_bin in crowd_percentile_labels:
                subset = df_class[df_class['crowd_bin'] == crowd_bin]

                metric_data['model'].append(model)
                metric_data['device_range'].append(device_ranges[crowd_bin])

                if len(subset) > 0:
                    tier_tasks = len(subset[subset['processing_tier'] == tier_name])
                    total_tasks = len(subset)
                    utilization_pct = (tier_tasks / total_tasks * 100) if total_tasks > 0 else 0
                    metric_data['metric_value'].append(utilization_pct)
                else:
                    # Use 0 for missing data, not NaN
                    metric_data['metric_value'].append(0)

        metric_df = pd.DataFrame(metric_data)
        metric_pivot = metric_df.pivot_table(index='device_range', columns='model', values='metric_value')
        # Reorder to match model order and fill any missing combinations with 0
        metric_pivot = metric_pivot.reindex(columns=models, fill_value=0)
        # Ensure row order matches device ranges
        metric_pivot = metric_pivot.reindex([device_ranges[cb] for cb in crowd_percentile_labels], fill_value=0)

        filename = f"utilization_{service_class.lower()}_{tier_short}.png"
        create_individual_plot(metric_pivot, col_idx, filename, 'utilization %')
        print(f"  [DONE] {filename}")

# ============================================================================
# DELAY BREAKDOWN PLOTS
# ============================================================================
print("\n[DELAY BREAKDOWN] Generating individual plots...")

for delay_name, metric_spec in delay_metrics.items():
    for service_class in service_classes:
        for col_idx, tier_name in enumerate(tier_names):
            tier_short = tier_short_names[col_idx]

            # Collect data for ALL models with CONSISTENT device ranges
            metric_data = {'model': [], 'device_range': [], 'metric_value': []}

            for model in models:
                if model not in all_models_data:
                    # Even if model not loaded, add 0 entries with consistent ranges
                    for crowd_bin in crowd_percentile_labels:
                        metric_data['model'].append(model)
                        metric_data['device_range'].append(device_ranges[crowd_bin])
                        metric_data['metric_value'].append(0)
                    continue

                df = all_models_data[model]
                df_class = df[df['service_class'] == service_class]

                for crowd_bin in crowd_percentile_labels:
                    subset = df_class[df_class['crowd_bin'] == crowd_bin]

                    metric_data['model'].append(model)
                    metric_data['device_range'].append(device_ranges[crowd_bin])

                    if len(subset) > 0:
                        tier_subset = subset[subset['processing_tier'] == tier_name]
                        column_name = metric_column_for_tier(metric_spec, tier_name)
                        if len(tier_subset) > 0 and column_name in tier_subset.columns:
                            metric_val = pd.to_numeric(tier_subset[column_name], errors='coerce').mean()
                        else:
                            metric_val = np.nan
                    else:
                        metric_val = np.nan

                    metric_data['metric_value'].append(metric_val)

            metric_df = pd.DataFrame(metric_data)
            metric_pivot = metric_df.pivot_table(index='device_range', columns='model', values='metric_value')
            # Reorder to match model/order. Missing delay values stay NaN so
            # absent tier data is not plotted as a real zero-delay result.
            metric_pivot = metric_pivot.reindex(columns=models)
            metric_pivot = metric_pivot.reindex([device_ranges[cb] for cb in crowd_percentile_labels])

            filename = f"delay_{delay_name}_{service_class.lower()}_{tier_short}.png"
            create_individual_plot(metric_pivot, col_idx, filename)
            print(f"  [DONE] {filename}")

# ============================================================================
# ENERGY BREAKDOWN PLOTS
# ============================================================================
print("\n[ENERGY BREAKDOWN] Generating individual plots...")

for energy_name, column_name in energy_metrics.items():
    for service_class in service_classes:
        for col_idx, tier_name in enumerate(tier_names):
            tier_short = tier_short_names[col_idx]

            # Collect data for ALL models with CONSISTENT device ranges
            metric_data = {'model': [], 'device_range': [], 'metric_value': []}

            for model in models:
                if model not in all_models_data:
                    # Even if model not loaded, add 0 entries with consistent ranges
                    for crowd_bin in crowd_percentile_labels:
                        metric_data['model'].append(model)
                        metric_data['device_range'].append(device_ranges[crowd_bin])
                        metric_data['metric_value'].append(0)
                    continue

                df = all_models_data[model]
                df_class = df[df['service_class'] == service_class]

                for crowd_bin in crowd_percentile_labels:
                    subset = df_class[df_class['crowd_bin'] == crowd_bin]

                    metric_data['model'].append(model)
                    metric_data['device_range'].append(device_ranges[crowd_bin])

                    if len(subset) > 0:
                        tier_subset = subset[subset['processing_tier'] == tier_name]
                        if len(tier_subset) > 0 and column_name in tier_subset.columns:
                            metric_val = tier_subset[column_name].mean()
                        else:
                            metric_val = 0  # Use 0 for missing data
                    else:
                        metric_val = 0  # Use 0 for missing data

                    metric_data['metric_value'].append(metric_val)

            metric_df = pd.DataFrame(metric_data)
            metric_pivot = metric_df.pivot_table(index='device_range', columns='model', values='metric_value')
            # Reorder to match model order and fill any missing combinations with 0
            metric_pivot = metric_pivot.reindex(columns=models, fill_value=0)
            # Ensure row order matches device ranges
            metric_pivot = metric_pivot.reindex([device_ranges[cb] for cb in crowd_percentile_labels], fill_value=0)

            filename = f"energy_{energy_name}_{service_class.lower()}_{tier_short}.png"
            create_individual_plot(metric_pivot, col_idx, filename)
            print(f"  [DONE] {filename}")

# ============================================================================
# COST BREAKDOWN PLOTS
# ============================================================================
print("\n[COST BREAKDOWN] Generating individual plots...")

for cost_name, column_name in cost_metrics.items():
    for service_class in service_classes:
        for col_idx, tier_name in enumerate(tier_names):
            tier_short = tier_short_names[col_idx]

            # Collect data for ALL models with CONSISTENT device ranges
            metric_data = {'model': [], 'device_range': [], 'metric_value': []}

            for model in models:
                if model not in all_models_data:
                    # Even if model not loaded, add 0 entries with consistent ranges
                    for crowd_bin in crowd_percentile_labels:
                        metric_data['model'].append(model)
                        metric_data['device_range'].append(device_ranges[crowd_bin])
                        metric_data['metric_value'].append(0)
                    continue

                df = all_models_data[model]
                df_class = df[df['service_class'] == service_class]

                for crowd_bin in crowd_percentile_labels:
                    subset = df_class[df_class['crowd_bin'] == crowd_bin]

                    metric_data['model'].append(model)
                    metric_data['device_range'].append(device_ranges[crowd_bin])

                    if len(subset) > 0:
                        tier_subset = subset[subset['processing_tier'] == tier_name]
                        if len(tier_subset) > 0 and column_name in tier_subset.columns:
                            metric_val = tier_subset[column_name].mean()
                        else:
                            metric_val = 0  # Use 0 for missing data
                    else:
                        metric_val = 0  # Use 0 for missing data

                    metric_data['metric_value'].append(metric_val)

            metric_df = pd.DataFrame(metric_data)
            metric_pivot = metric_df.pivot_table(index='device_range', columns='model', values='metric_value')
            # Reorder to match model order and fill any missing combinations with 0
            metric_pivot = metric_pivot.reindex(columns=models, fill_value=0)
            # Ensure row order matches device ranges
            metric_pivot = metric_pivot.reindex([device_ranges[cb] for cb in crowd_percentile_labels], fill_value=0)

            filename = f"cost_{cost_name}_{service_class.lower()}_{tier_short}.png"
            create_individual_plot(metric_pivot, col_idx, filename)
            print(f"  [DONE] {filename}")

print("\n" + "=" * 120)
print(f"ALL INDIVIDUAL PLOTS GENERATED IN: {output_dir}")
print("=" * 120)
print(f"""
COMPREHENSIVE CROWD PLOTTER SUMMARY:

Naming convention: [metric]_[component]_[service_class]_[tier].png
This enables automatic grouping: all plots for one service class and metric sort together!

[TASK ALLOCATION] 3 service classes × 4 tiers = 12 plots
  task_allocation_urllc_onboard.png, task_allocation_urllc_mec.png, ...

[TIER UTILIZATION] 3 service classes × 4 tiers = 12 plots
  utilization_urllc_onboard.png, utilization_urllc_mec.png, ...

[DELAY BREAKDOWN] 5 delay types × 3 service classes × 4 tiers = 60 plots
  delay_propagation_urllc_onboard.png, delay_propagation_urllc_mec.png, ...
  delay_transmission_urllc_onboard.png, ...
  delay_processing_urllc_onboard.png, ...
  delay_queue_urllc_onboard.png, ...
  delay_total_urllc_onboard.png, ...

[ENERGY BREAKDOWN] 5 energy types × 3 service classes × 4 tiers = 60 plots
  energy_communication_urllc_onboard.png, ...
  energy_processing_urllc_onboard.png, ...
  energy_propulsion_urllc_onboard.png, ...
  energy_operation_urllc_onboard.png, ...
  energy_total_urllc_onboard.png, ...

[COST BREAKDOWN] 5 cost types × 3 service classes × 4 tiers = 60 plots
  cost_transmission_urllc_onboard.png, ...
  cost_processing_urllc_onboard.png, ...
  cost_communication_urllc_onboard.png, ...
  cost_propulsion_urllc_onboard.png, ...
  cost_total_urllc_onboard.png, ...

TOTAL: 204 individual plots
       Organized by: metric -> component -> service class -> tier

All configured models plotted (a2c, double_dqn, ppo, q_learning)
Tier mapping: onboard=LOCAL_DEVICE, mec=MEC, uavbs=UAV_BS, cloud=CLOUD
Service classes: urllc, mmtc, embb

Each plot shows: Y-axis = Connected Devices (device ranges)
                 X-axis = RL Models
                 Heatmap values = Metric value
""")

print("\nAnalysis complete!")

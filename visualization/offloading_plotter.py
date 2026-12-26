#!/usr/bin/env python3
"""
OFFLOADING PLOTTER V2: Model Comparison Only (Percentile-Based Binning)
Analyzes crowd-aware tier selection across RL algorithms with future-proof percentile binning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import shared configuration
from plot_config import (
    COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
    FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, GRID_ALPHA, GRID_LINEWIDTH, GRID_LINESTYLE,
    SERVICE_CLASSES, LEGEND_NCOL, LEGEND_FRAMEALPHA, load_model_seeds, RESULTS_PHASE
)

# Setup
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('default')

base_path = Path("output/evaluation/offloading")
models = ACTIVE_MODELS
output_dir = Path("visualization/offloading_plots")
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 120)
print("OFFLOADING PLOTTER V2: Model Comparison (Percentile-Based Crowd Binning)")
print("=" * 120)

# Load all model data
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
        df['model'] = model

        # Normalize tier names
        if 'allocated_tier' in df.columns:
            df['allocated_tier'] = df['allocated_tier'].str.strip().str.upper()
        if 'processing_tier' in df.columns:
            df['processing_tier'] = df['processing_tier'].str.strip().str.upper()

        all_models_data[model] = df
        print(f"  [OK] {model}: {len(df):,} tasks")
    except Exception as e:
        print(f"  [FAIL] {model}: {str(e)[:50]}")

if not all_models_data:
    print("No models loaded. Exiting.")
    exit()

# ============================================================================
# PREPARE CROWD SIZE BINS (PERCENTILE-BASED - FUTURE-PROOF)
# ============================================================================
print("\nPreparing percentile-based crowd binning (future-proof)...")

# Combine all data to get global percentiles
combined_df = pd.concat(all_models_data.values(), ignore_index=True)

# Create percentile bins based on combined dataset
percentiles = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
crowd_bins_global = combined_df['active_devices_this_round'].quantile(percentiles).values
crowd_percentile_labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']

print(f"  Percentile bins (actual device counts): {[int(x) for x in crowd_bins_global]}")

# Apply binning to each model
for model_name, df in all_models_data.items():
    df['crowd_bin'] = pd.cut(
        df['active_devices_this_round'],
        bins=crowd_bins_global,
        labels=crowd_percentile_labels,
        include_lowest=True
    )

print(f"  Applied to {len(all_models_data)} models")

# ============================================================================
# SECTION 1: 6-PANEL TIER SELECTION COMPARISON (ALL MODELS BY CROWD)
# ============================================================================
print("\n[SECTION 1] Model Comparison: Individual Tier Selection by Crowd Size (6-panel)")

fig_1 = plt.figure(figsize=(16, 10), dpi=FIGURE_DPI)
fig_1.patch.set_facecolor('white')

for idx, model in enumerate(models, 1):
    if model not in all_models_data:
        continue

    ax = plt.subplot(2, 3, idx)
    df = all_models_data[model]

    tier_selection = pd.crosstab(
        df['crowd_bin'],
        df['processing_tier'],
        normalize='index'
    ) * 100

    sns.heatmap(
        tier_selection,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        cbar_kws={'label': 'Selection %'},
        linewidths=0.5,
        ax=ax,
        vmin=0,
        vmax=100,
        cbar=(idx == 6)
    )

    ax.set_title(f'{MODEL_ALIASES.get(model, model).upper()}',
                 fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
    ax.set_xlabel('Processing Tier', fontsize=9)
    ax.set_ylabel('Crowd Load (Percentile)' if idx in [1, 4] else '', fontsize=9)
    ax.tick_params(axis='both', labelsize=8)

# Remove figure-level title (filename indicates content)
plt.tight_layout()
filename_1 = "01_model_task_allocation_by_tier_and_crowd_6panel.png"
plt.savefig(output_dir / filename_1, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
print(f"  [DONE] {filename_1}")
plt.close(fig_1)

# Line-chart version of Section 1. This keeps the same aggregation as the
# heatmap, but makes crowd-driven tier shifts easier to read in a paper figure.
fig_1_line = plt.figure(figsize=(16, 10), dpi=FIGURE_DPI)
fig_1_line.patch.set_facecolor('white')
tier_line_colors = {
    'LOCAL_DEVICE': '#2ca25f',
    'MEC': '#3182bd',
    'UAV_BS': '#e6550d',
    'CLOUD': '#de2d26',
}
tier_markers = {
    'LOCAL_DEVICE': 'o',
    'MEC': 's',
    'UAV_BS': '^',
    'CLOUD': 'D',
}

for idx, model in enumerate(models, 1):
    if model not in all_models_data:
        continue

    ax = plt.subplot(2, 3, idx)
    df = all_models_data[model]

    tier_selection = pd.crosstab(
        df['crowd_bin'],
        df['processing_tier'],
        normalize='index'
    ) * 100
    tier_selection = tier_selection.reindex(crowd_percentile_labels)

    x = np.arange(len(crowd_percentile_labels))
    for tier in ['LOCAL_DEVICE', 'MEC', 'UAV_BS', 'CLOUD']:
        values = tier_selection[tier].values if tier in tier_selection.columns else np.zeros(len(x))
        ax.plot(
            x,
            values,
            marker=tier_markers[tier],
            linewidth=2.0,
            markersize=5,
            color=tier_line_colors[tier],
            label=tier.replace('_', '-')
        )

    ax.set_title(f'{MODEL_ALIASES.get(model, model).upper()}',
                 fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
    ax.set_xlabel('Crowd Load (Percentile)', fontsize=9)
    ax.set_ylabel('Selection (%)' if idx in [1, 4] else '', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(crowd_percentile_labels, rotation=30, ha='right')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
    if idx == 1:
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=2)

plt.tight_layout()
filename_1_line = "01_model_task_allocation_by_tier_and_crowd_6panel_line.png"
plt.savefig(output_dir / filename_1_line, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
print(f"  [DONE] {filename_1_line}")
plt.close(fig_1_line)

# ============================================================================
# SECTION 2: 5-PANEL METRIC COMPARISON (ALL TIERS + DELAY)
# ============================================================================
print("\n[SECTION 2] Model Comparison: Tier Usage & Delay by Crowd Load (5-panel)")

# Prepare comparison data
comparison_data = {
    'model': [],
    'crowd_bin': [],
    'tier_local_pct': [],
    'tier_mec_pct': [],
    'tier_uav_pct': [],
    'tier_cloud_pct': [],
    'avg_delay': []
}

for model in models:
    if model not in all_models_data:
        continue

    df = all_models_data[model]
    for crowd_bin in crowd_percentile_labels:
        subset = df[df['crowd_bin'] == crowd_bin]

        if len(subset) == 0:
            continue

        # Tier selection
        tier_counts = subset['processing_tier'].value_counts(normalize=True) * 100
        local_pct = tier_counts.get('LOCAL_DEVICE', 0)
        mec_pct = tier_counts.get('MEC', 0)
        uav_pct = tier_counts.get('UAV_BS', 0)
        cloud_pct = tier_counts.get('CLOUD', 0)

        # Delay
        avg_delay = subset['e2e_delay_ms'].mean()

        # Get actual device range for this bin
        min_devices = int(subset['active_devices_this_round'].min())
        max_devices = int(subset['active_devices_this_round'].max())

        comparison_data['model'].append(model)
        comparison_data['crowd_bin'].append(f"{crowd_bin}\n({min_devices}-{max_devices})")
        comparison_data['tier_local_pct'].append(local_pct)
        comparison_data['tier_mec_pct'].append(mec_pct)
        comparison_data['tier_uav_pct'].append(uav_pct)
        comparison_data['tier_cloud_pct'].append(cloud_pct)
        comparison_data['avg_delay'].append(avg_delay)

comp_df = pd.DataFrame(comparison_data)

fig_2 = plt.figure(figsize=(20, 5), dpi=FIGURE_DPI)
fig_2.patch.set_facecolor('white')

# Panel 1: LOCAL_DEVICE
ax1 = plt.subplot(1, 5, 1)
local_pivot = comp_df.pivot_table(index='crowd_bin', columns='model', values='tier_local_pct')
sns.heatmap(local_pivot, annot=True, fmt='.1f', cmap='Greens', cbar_kws={'label': 'Task %'},
            linewidths=0.5, ax=ax1, vmin=0, vmax=100)
ax1.set_title('LOCAL_DEVICE', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
ax1.set_xlabel('RL Model', fontsize=9)
ax1.set_ylabel('Crowd Load', fontsize=9)
ax1.tick_params(axis='both', labelsize=8)

# Panel 2: MEC
ax2 = plt.subplot(1, 5, 2)
mec_pivot = comp_df.pivot_table(index='crowd_bin', columns='model', values='tier_mec_pct')
sns.heatmap(mec_pivot, annot=True, fmt='.1f', cmap='Blues', cbar_kws={'label': 'Task %'},
            linewidths=0.5, ax=ax2, vmin=0, vmax=100)
ax2.set_title('MEC', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
ax2.set_xlabel('RL Model', fontsize=9)
ax2.tick_params(axis='both', labelsize=8)

# Panel 3: UAV_BS
ax3 = plt.subplot(1, 5, 3)
uav_pivot = comp_df.pivot_table(index='crowd_bin', columns='model', values='tier_uav_pct')
sns.heatmap(uav_pivot, annot=True, fmt='.1f', cmap='Oranges', cbar_kws={'label': 'Task %'},
            linewidths=0.5, ax=ax3, vmin=0, vmax=100)
ax3.set_title('UAV_BS', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
ax3.set_xlabel('RL Model', fontsize=9)
ax3.tick_params(axis='both', labelsize=8)

# Panel 4: CLOUD
ax4 = plt.subplot(1, 5, 4)
cloud_pivot = comp_df.pivot_table(index='crowd_bin', columns='model', values='tier_cloud_pct')
sns.heatmap(cloud_pivot, annot=True, fmt='.1f', cmap='Reds', cbar_kws={'label': 'Task %'},
            linewidths=0.5, ax=ax4, vmin=0, vmax=100)
ax4.set_title('CLOUD', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
ax4.set_xlabel('RL Model', fontsize=9)
ax4.tick_params(axis='both', labelsize=8)

# Panel 5: Delay
ax5 = plt.subplot(1, 5, 5)
delay_pivot = comp_df.pivot_table(index='crowd_bin', columns='model', values='avg_delay')
sns.heatmap(delay_pivot, annot=True, fmt='.1f', cmap='RdYlGn_r', cbar_kws={'label': 'Delay (ms)'},
            linewidths=0.5, ax=ax5)
ax5.set_title('E2E Delay', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
ax5.set_xlabel('RL Model', fontsize=9)
ax5.tick_params(axis='both', labelsize=8)

# Remove figure-level title (filename indicates content)
plt.tight_layout()
filename_2 = "02_model_task_allocation_all_tiers_and_delay_5panel.png"
plt.savefig(output_dir / filename_2, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
print(f"  [DONE] {filename_2}")
plt.close(fig_2)

# Line-chart version of Section 2. Each panel keeps one metric and compares
# all models over the same crowd-load axis.
fig_2_line = plt.figure(figsize=(20, 5), dpi=FIGURE_DPI)
fig_2_line.patch.set_facecolor('white')

line_metrics = [
    ('tier_local_pct', 'LOCAL_DEVICE', 'Task %'),
    ('tier_mec_pct', 'MEC', 'Task %'),
    ('tier_uav_pct', 'UAV_BS', 'Task %'),
    ('tier_cloud_pct', 'CLOUD', 'Task %'),
    ('avg_delay', 'E2E Delay', 'Delay (ms)'),
]

for panel_idx, (metric_col, title, ylabel) in enumerate(line_metrics, 1):
    ax = plt.subplot(1, 5, panel_idx)
    for model in models:
        if model not in all_models_data:
            continue
        model_rows = comp_df[comp_df['model'] == model].copy()
        model_rows['crowd_order'] = model_rows['crowd_bin'].str.extract(r'(^[0-9]+-[0-9]+%)')[0]
        model_rows['crowd_order'] = pd.Categorical(
            model_rows['crowd_order'],
            categories=crowd_percentile_labels,
            ordered=True
        )
        model_rows = model_rows.sort_values('crowd_order')
        if model_rows.empty:
            continue
        ax.plot(
            np.arange(len(model_rows)),
            model_rows[metric_col],
            marker='o',
            linewidth=2.0,
            markersize=5,
            color=COLORS_MODELS.get(model, None),
            label=MODEL_ALIASES.get(model, model)
        )

    ax.set_title(title, fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
    ax.set_xlabel('Crowd Load', fontsize=9)
    ax.set_ylabel(ylabel if panel_idx == 1 or metric_col == 'avg_delay' else '', fontsize=9)
    ax.set_xticks(np.arange(len(crowd_percentile_labels)))
    ax.set_xticklabels(crowd_percentile_labels, rotation=30, ha='right')
    if metric_col != 'avg_delay':
        ax.set_ylim(0, 100)
    ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
    if panel_idx == 5:
        ax.legend(fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA)

plt.tight_layout()
filename_2_line = "02_model_task_allocation_all_tiers_and_delay_5panel_line.png"
plt.savefig(output_dir / filename_2_line, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
print(f"  [DONE] {filename_2_line}")
plt.close(fig_2_line)

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 120)
print(f"ALL PLOTS GENERATED IN: {output_dir}")
print("=" * 120)
print("""
OFFLOADING PLOTTER V2 SUMMARY (Streamlined - Percentile-Based Binning):

  [1] Model Comparison: Individual Tier Selection (6-panel)
      - Shows how each RL model (DQN, PPO, A2C, Q-Learning, Double_DQN) adapts to crowd
      - X-axis: Processing Tier (LOCAL, MEC, UAV_BS, CLOUD)
      - Y-axis: Crowd Load Percentile (0-20%, 20-40%, ..., 80-100%)
      - Future-proof: Automatically scales to any device count

  [2] Model Comparison: All Tiers + Delay (5-panel)
      - Consolidated view: LOCAL_DEVICE, MEC, UAV_BS, CLOUD, E2E Delay
      - Rows: Crowd Load Percentile (with actual device ranges in labels)
      - Columns: RL Models
      - Identifies which model is most crowd-aware and cost-efficient

TOTAL PLOTS: 2 visualizations

KEY INSIGHTS:
  - Which RL model adapts best to crowd dynamics?
  - How does tier preference change as crowd grows?
  - Trade-off: Cost (LOCAL) vs Reliability (MEC) vs Latency
  - Future-proof binning: Works with any device configuration

BINNING STRATEGY: Percentile-Based
  - Advantage: Auto-scales to any device range (0-300, 0-1000, etc.)
  - Robustness: Each percentile bin contains equal volume of data
  - Interpretability: Device ranges shown in heatmap labels
""")

print("\nAnalysis complete!")

#!/usr/bin/env python3
"""
CROWD PLOTTER REVISED: combined-tier figures for device crowds.

Replaces the 204 per-(metric, service, tier) panels of
crowd_plotter_comprehensive.py with two consolidated views per metric:

- heatmaps/: model x tier annotated heatmap, one plot per service class.
  Shows WHICH tiers each model uses and what the metric costs there.
  Color scale is shared across the three service classes of a metric so
  the plots stay comparable when assembled side by side.
- lines/:    overall (tier-mixed) mean per model vs crowd size, one plot
  per service class. Shows how the models actually differ end to end,
  since per-tier values are nearly identical across models.

Composition metrics (task allocation, tier utilization) get the same two
views: the model x tier share heatmap, and per-tier share lines vs crowd
size where the tier acts as the metric's component
(e.g. allocation_mec_urllc = % of URLLC tasks allocated to MEC).

Every plot is stored individually with no title text; captions come from
the filename: [metric]_[component]_[service_class].png
e.g. delay_processing_urllc.png - sorts by metric, then component, then
service class.

Output: visualization/crowd_revised/{heatmaps,lines}/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from plot_config import (
    COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_DPI,
    FONTSIZE_AXIS_LABEL, SERVICE_CLASSES, load_model_seeds, RESULTS_PHASE
)

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('default')

base_path = Path("output/evaluation/offloading")
models = ACTIVE_MODELS
output_dir = Path("visualization/crowd_revised")
heatmap_dir = output_dir / "heatmaps"
lines_dir = output_dir / "lines"
heatmap_dir.mkdir(parents=True, exist_ok=True)
lines_dir.mkdir(parents=True, exist_ok=True)
service_classes = ['URLLC', 'mMTC', 'eMBB']

FIGSIZE_HEATMAP = (5.2, 3.6)
FIGSIZE_LINES = (5.2, 3.6)

DDQN_MODEL_KEY = 'double_dqn'


def line_style_for_model(model):
    """Keep Double DQN visibly above overlapping model lines."""
    if model == DDQN_MODEL_KEY:
        return {'marker': 'D', 'ms': 4, 'zorder': 4}
    return {'marker': 'o', 'ms': 5, 'zorder': 3}


# Tier mapping
tier_names = ['LOCAL_DEVICE', 'MEC', 'UAV_BS', 'CLOUD']
tier_labels = {'LOCAL_DEVICE': 'Onboard', 'MEC': 'MEC', 'UAV_BS': 'UAV BS', 'CLOUD': 'Cloud'}

# ============================================================================
# METRICS DEFINITIONS (same families as crowd_plotter_comprehensive.py)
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

# family -> (metrics dict, unit label, colormap, annotation format)
metric_families = {
    'delay': (delay_metrics, 'ms', 'YlOrRd', '.1f'),
    'energy': (energy_metrics, 'J', 'YlGnBu', '.2g'),
    'cost': (cost_metrics, 'cost units', 'RdPu', '.2g'),
}


def metric_column_for_tier(metric_spec, tier_name):
    if isinstance(metric_spec, dict):
        return metric_spec.get(tier_name, metric_spec.get('default'))
    return metric_spec


def effective_column(df, metric_spec, out_name):
    """Resolve a per-tier metric spec into one column usable across tiers."""
    if isinstance(metric_spec, dict):
        values = pd.to_numeric(df[metric_spec['default']], errors='coerce')
        for tier, column in metric_spec.items():
            if tier == 'default':
                continue
            mask = df['processing_tier'] == tier
            values = values.where(~mask, pd.to_numeric(df[column], errors='coerce'))
        df[out_name] = values
    else:
        df[out_name] = pd.to_numeric(df[metric_spec], errors='coerce')
    return out_name


# Columns actually needed, so the 300 MB CSVs load quickly
metric_columns = set()
for metrics, _, _, _ in metric_families.values():
    for spec in metrics.values():
        if isinstance(spec, dict):
            metric_columns.update(spec.values())
        else:
            metric_columns.add(spec)
usecols = sorted(metric_columns | {
    'service_class', 'processing_tier', 'allocated_tier', 'active_devices_this_round'
})

print("=" * 120)
print("CROWD PLOTTER REVISED: model x tier heatmaps + overall-per-model lines")
print("=" * 120)

# ============================================================================
# LOAD DATA
# ============================================================================
print("\nLoading model data...")
all_models_data = {}
print(f"  phase: {RESULTS_PHASE} (set SMARTCITY_PLOT_PHASE to change)")
for model in models:
    try:
        df = load_model_seeds(model, usecols)   # all seeds, tagged with `seed`
        if df is None or df.empty:
            print(f"  [SKIP] {model}: no data found")
            continue
        df['active_devices_this_round'] = pd.to_numeric(df['active_devices_this_round'], errors='coerce')
        df['service_class'] = df['service_class'].astype(str).str.strip()
        df['processing_tier'] = df['processing_tier'].astype(str).str.strip().str.upper()
        df['allocated_tier'] = df['allocated_tier'].astype(str).str.strip().str.upper()
        df['model'] = model
        all_models_data[model] = df
        print(f"  [OK] {model}: {len(df):,} tasks across {df['seed'].nunique()} seed(s)")
    except Exception as e:
        print(f"  [FAIL] {model}: {str(e)[:50]}")

# Only plot models that actually have data (a zero-filled column for a
# missing model reads as a real measurement).
models = [m for m in models if m in all_models_data]
model_display = [MODEL_ALIASES.get(m, m) for m in models]

# Percentile crowd bins, global across models (same as comprehensive plotter)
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
combined_df = pd.concat(all_models_data.values(), ignore_index=True)

device_ranges = {}
for idx, crowd_bin in enumerate(crowd_percentile_labels):
    subset = combined_df[combined_df['crowd_bin'] == crowd_bin]
    if len(subset) > 0:
        min_dev = int(subset['active_devices_this_round'].min())
        max_dev = int(subset['active_devices_this_round'].max())
        device_ranges[crowd_bin] = f"{min_dev}-{max_dev}"
    else:
        device_ranges[crowd_bin] = f"Bin{idx}"
crowd_xticklabels = [device_ranges[b] for b in crowd_percentile_labels]
print(f"  Percentile bins: {[int(x) for x in crowd_bins_global]}")

# ============================================================================
# HELPER: model x tier heatmaps, one plot per service class
# ============================================================================
def create_heatmap_plots(matrix_for_service, filename_for_service, cbar_label, cmap,
                         annot_fmt='.1f', log_scale=True, vmax_fixed=None):
    """matrix_for_service(service) -> DataFrame models x tiers (NaN = tier unused).
    Saves one square plot per service class with a shared color scale."""
    matrices = {svc: matrix_for_service(svc) for svc in service_classes}

    # Unused tiers plot as 0 in the colormap's base color, not as white gaps.
    # Under LogNorm a 0 is masked, so route masked cells to the base color too.
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(cmap_obj(0.0))

    if vmax_fixed is not None:
        norm, vmin, vmax = None, 0, vmax_fixed
    else:
        all_vals = np.concatenate([m.values.ravel() for m in matrices.values()])
        positive = all_vals[np.isfinite(all_vals) & (all_vals > 0)]
        if log_scale and len(positive) > 0 and positive.max() / positive.min() > 20:
            norm, vmin, vmax = LogNorm(vmin=positive.min(), vmax=positive.max()), None, None
            cbar_label = f"{cbar_label} (log)"
        else:
            norm = None
            vmin = 0
            vmax = positive.max() if len(positive) > 0 else 1

    saved = []
    for svc in service_classes:
        filename = filename_for_service(svc)
        fig, ax = plt.subplots(figsize=FIGSIZE_HEATMAP)
        fig.patch.set_facecolor('white')
        mat = matrices[svc]
        if mat.isna().all().all():
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            mat = mat.fillna(0)
            sns.heatmap(mat, annot=True, fmt=annot_fmt, annot_kws={'size': 8},
                        cmap=cmap_obj, norm=norm, vmin=vmin, vmax=vmax,
                        linewidths=0.5, ax=ax,
                        cbar_kws={'label': cbar_label})
            ax.tick_params(axis='both', labelsize=8)
            ax.tick_params(axis='y', rotation=0)
        plt.tight_layout()
        plt.savefig(heatmap_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved.append(filename)
    return saved


# ============================================================================
# HELPER: overall-per-model line plots, one plot per service class
# ============================================================================
def create_line_plots(column, filename_for_service, ylabel):
    grouped = (combined_df.groupby(['service_class', 'model', 'crowd_bin'], observed=True)
               [column].mean().reset_index())
    x = np.arange(len(crowd_percentile_labels))
    saved = []
    for svc in service_classes:
        filename = filename_for_service(svc)
        fig, ax = plt.subplots(figsize=FIGSIZE_LINES)
        fig.patch.set_facecolor('white')
        for model in models:
            subset = grouped[(grouped['service_class'] == svc) & (grouped['model'] == model)]
            values = subset.set_index('crowd_bin')[column]
            y = np.array([values.get(b, np.nan) for b in crowd_percentile_labels], dtype=float)
            ax.plot(x, y, lw=1.8, **line_style_for_model(model),
                    label=MODEL_ALIASES.get(model, model),
                    color=COLORS_MODELS.get(model))
        ax.set_xticks(x)
        ax.set_xticklabels(crowd_xticklabels, rotation=0, fontsize=8)
        ax.set_xlabel('Connected Devices', fontsize=FONTSIZE_AXIS_LABEL)
        ax.set_ylabel(ylabel, fontsize=FONTSIZE_AXIS_LABEL)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(lines_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved.append(filename)
    return saved


# ============================================================================
# TASK ALLOCATION / TIER UTILIZATION
# Heatmaps: model x tier share per service class ([metric]_share_[service]).
# Lines: per-tier share vs crowd size, models compared
#        ([metric]_[tier]_[service]) - the tier is the metric's component.
# ============================================================================
tier_short_names = {'LOCAL_DEVICE': 'onboard', 'MEC': 'mec',
                    'UAV_BS': 'uavbs', 'CLOUD': 'cloud'}


def share_matrix(service_class, tier_column):
    mat = pd.DataFrame(np.nan, index=model_display,
                       columns=[tier_labels[t] for t in tier_names])
    for model in models:
        subset = all_models_data[model]
        subset = subset[subset['service_class'] == service_class]
        total = len(subset)
        if total == 0:
            continue
        for tier in tier_names:
            share = (subset[tier_column] == tier).sum() / total * 100
            mat.loc[MODEL_ALIASES.get(model, model), tier_labels[tier]] = share
    return mat


def create_share_line_plots(tier_column, metric_prefix, ylabel_template):
    """Per-tier share vs crowd size, one plot per (tier, service class)."""
    counts = (combined_df.groupby(['service_class', 'model', 'crowd_bin'], observed=True)
              .size().rename('total').reset_index())
    for tier in tier_names:
        tier_counts = (combined_df[combined_df[tier_column] == tier]
                       .groupby(['service_class', 'model', 'crowd_bin'], observed=True)
                       .size().rename('tier_tasks').reset_index())
        shares = counts.merge(tier_counts, on=['service_class', 'model', 'crowd_bin'], how='left')
        shares['tier_tasks'] = shares['tier_tasks'].fillna(0)
        shares['share'] = shares['tier_tasks'] / shares['total'] * 100

        x = np.arange(len(crowd_percentile_labels))
        for svc in service_classes:
            filename = f'{metric_prefix}_{tier_short_names[tier]}_{svc.lower()}.png'
            fig, ax = plt.subplots(figsize=FIGSIZE_LINES)
            fig.patch.set_facecolor('white')
            for model in models:
                subset = shares[(shares['service_class'] == svc) & (shares['model'] == model)]
                values = subset.set_index('crowd_bin')['share']
                y = np.array([values.get(b, np.nan) for b in crowd_percentile_labels], dtype=float)
                ax.plot(x, y, lw=1.8, **line_style_for_model(model),
                        label=MODEL_ALIASES.get(model, model),
                        color=COLORS_MODELS.get(model))
            ax.set_xticks(x)
            ax.set_xticklabels(crowd_xticklabels, rotation=0, fontsize=8)
            ax.set_xlabel('Connected Devices', fontsize=FONTSIZE_AXIS_LABEL)
            ax.set_ylabel(ylabel_template.format(tier=tier_labels[tier]), fontsize=FONTSIZE_AXIS_LABEL)
            ax.set_ylim(-2, 102)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(lines_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
            plt.close(fig)
        print(f"  [DONE] {metric_prefix}_{tier_short_names[tier]}_{{urllc,mmtc,embb}}.png (lines)")


print("\n[TASK ALLOCATION] model x tier heatmaps + per-tier share lines...")
saved = create_heatmap_plots(lambda svc: share_matrix(svc, 'allocated_tier'),
                             lambda svc: f'allocation_share_{svc.lower()}.png',
                             'Task allocation (%)', 'Greens',
                             annot_fmt='.1f', vmax_fixed=100)
print(f"  [DONE] {', '.join(saved)}")
create_share_line_plots('allocated_tier', 'allocation', 'Tasks allocated to {tier} (%)')

print("\n[TIER UTILIZATION] model x tier heatmaps + per-tier share lines...")
saved = create_heatmap_plots(lambda svc: share_matrix(svc, 'processing_tier'),
                             lambda svc: f'utilization_share_{svc.lower()}.png',
                             'Tier utilization (%)', 'Blues',
                             annot_fmt='.1f', vmax_fixed=100)
print(f"  [DONE] {', '.join(saved)}")
create_share_line_plots('processing_tier', 'utilization', 'Tasks processed on {tier} (%)')

# ============================================================================
# DELAY / ENERGY / COST (heatmaps + lines per metric component)
# ============================================================================
for family, (metrics, unit, cmap, annot_fmt) in metric_families.items():
    print(f"\n[{family.upper()}] heatmaps + lines...")
    for metric_name, metric_spec in metrics.items():
        eff_col = effective_column(combined_df, metric_spec, f'_{family}_{metric_name}')

        per_tier = (combined_df.groupby(['service_class', 'processing_tier', 'model'],
                                        observed=True)[eff_col].mean().reset_index())

        def metric_matrix(service_class, per_tier=per_tier, eff_col=eff_col):
            mat = pd.DataFrame(np.nan, index=model_display,
                               columns=[tier_labels[t] for t in tier_names])
            subset = per_tier[per_tier['service_class'] == service_class]
            for _, row in subset.iterrows():
                if row['processing_tier'] in tier_names:
                    mat.loc[MODEL_ALIASES.get(row['model'], row['model']),
                            tier_labels[row['processing_tier']]] = row[eff_col]
            return mat

        # [metric]_[component]_[service_class].png in both folders
        def plot_filename(svc, family=family, metric_name=metric_name):
            return f'{family}_{metric_name}_{svc.lower()}.png'

        create_heatmap_plots(metric_matrix, plot_filename,
                             f'{family.capitalize()} {metric_name} ({unit})',
                             cmap, annot_fmt=annot_fmt)
        create_line_plots(eff_col, plot_filename,
                          f'Mean {family} {metric_name} ({unit})')
        print(f"  [DONE] {family}_{metric_name}_{{urllc,mmtc,embb}}.png (heatmaps + lines)")

# ============================================================================
# SUMMARY
# ============================================================================
n_heat = len(list(heatmap_dir.glob('*.png')))
n_line = len(list(lines_dir.glob('*.png')))
print(f"""
{'=' * 120}
DONE
  {heatmap_dir}: {n_heat} plots (model x tier per service class)
  {lines_dir}: {n_line} plots (overall per model vs crowd size)
Naming: [metric]_[component]_[service_class].png  e.g. delay_processing_urllc.png
Plots carry no title text - the filename is the caption.
Heatmap cells showing 0 in the base color mean the model never used that tier
for that service class (no tasks recorded there).
{'=' * 120}
""")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import shared configuration
from plot_config import (
    COLORS_MODELS, MODEL_ALIASES, ACTIVE_MODELS, FIGURE_SIZE_SQUARE, FIGURE_DPI,
    FONTSIZE_AXIS_LABEL, FONTSIZE_LEGEND, GRID_ALPHA, GRID_LINEWIDTH, GRID_LINESTYLE,
    SHADING_ALPHA, LEGEND_NCOL, LEGEND_FRAMEALPHA,
    SERVICE_CLASSES, OUTPUT_DIR, load_model_seeds, RESULTS_PHASE
)

# Setup
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('default')

base_path = Path("output/evaluation/offloading")
models = ACTIVE_MODELS

ENERGY_COLUMNS = [
    'battery_draw_j', 'battery_capacity_j', 'device_battery_ratio',
    'total_energy_j', 'device_tx_energy_j', 'device_local_compute_energy_j',
    'proc_energy_j', 'device_battery_before_j', 'device_battery_after_j',
]
RESULT_COLUMNS = {
    'round', 'service_class', 'device_type', 'device_id', *ENERGY_COLUMNS,
}


# Line-clarity styling for overlapping model curves (same convention agreed
# for crowd_plotter_revised): distinct dash pattern + marker per model,
# marker positions staggered so coincident lines stay individually visible,
# hero models (DQN/Double DQN) thicker, drawn on top, with a white halo.
# Data values are never offset -- separation is purely visual styling.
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


def model_marker(model):
    return model_style(model)['marker']


def device_line_zorder(model):
    return model_style(model)['zorder']


DEVICE_LINEWIDTH = 0.8
DEVICE_MARKERSIZE = 4
DEVICE_LINE_ALPHA = 0.85
DEVICE_BAND_ALPHA = 0.14

service_classes = SERVICE_CLASSES
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 120)
print("ENERGY PLOTTER: Service-Class & Device-Model Analysis")
print("=" * 120)

# Load all model data
print("\nLoading model data...")
all_models_data = {}
print(f"  phase: {RESULTS_PHASE} (set SMARTCITY_PLOT_PHASE to change)")
for model in models:
    try:
        # Seed-aware: concatenates every seed's results.csv (adds a `seed`
        # column) so the per-round bands below span seeds, not one run.
        df = load_model_seeds(model, RESULT_COLUMNS)
        if df is None or df.empty:
            print(f"  [SKIP] {model}: no data found")
            continue
        df['round'] = pd.to_numeric(df['round'], errors='coerce')
        df['model'] = model

        # Convert energy columns
        for col in ENERGY_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        all_models_data[model] = df
        n_seeds = df['seed'].nunique() if 'seed' in df.columns else 1
        print(f"  [OK] {model}: {len(df):,} tasks across {n_seeds} seed(s)")
    except Exception as e:
        print(f"  [FAIL] {model}: {str(e)[:50]}")

if not all_models_data:
    print("No models loaded. Exiting.")
    exit()

# ============================================================================
# SECTION 1: PRIORITY 1 - MULTI-MODEL COMPARISON BY SERVICE CLASS (18 plots)
# ============================================================================
print("\n[SECTION 1] Priority 1 - Multi-Model Comparison (6 metrics x 3 service classes = 18 plots)")

comparison_params = [
    ('device_battery_ratio', 'Device Battery Ratio (%)', True),
    ('battery_draw_j', 'Battery Draw (J/task)', False),
    ('device_tx_energy_j', 'TX Energy (J/task)', False),
    ('device_local_compute_energy_j', 'Local Compute (J/task)', False),
    ('total_energy_j', 'Total Energy (J/task)', False),
    ('proc_energy_j', 'Server Energy (J/task)', False),
]

for param_col, param_label, is_ratio in comparison_params:
    for service_class in service_classes:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)

        has_data = False
        max_round_seen = 0
        for model in models:
            if model not in all_models_data:
                continue

            df = all_models_data[model].copy()

            # Check if column exists
            if param_col not in df.columns:
                continue

            # Filter by service class
            df_filtered = df[df['service_class'] == service_class].copy()
            df_clean = df_filtered.dropna(subset=['round', param_col])

            if len(df_clean) == 0:
                continue

            has_data = True
            has_data = True
            max_round_seen = max(max_round_seen, int(df_clean['round'].max()))
            # Group by 50-round batches, PER SEED, then aggregate across seeds so
            # the shaded band is the observed seed spread (min-max) and the line
            # is the seed mean -- same convention as the training figures.
            df_clean['batch'] = ((df_clean['round'] - 1) // 50).astype(int)
            per_seed = (
                df_clean.groupby(['batch', 'seed'])[param_col].mean()
                .unstack('seed')
            )
            if is_ratio:
                per_seed = per_seed * 100

            round_axis = (per_seed.index.to_numpy() + 1) * 50
            mean = per_seed.mean(axis=1).to_numpy()
            lo = per_seed.min(axis=1).to_numpy()
            hi = per_seed.max(axis=1).to_numpy()
            style = model_style(model)
            if per_seed.shape[1] > 1:
                ax.fill_between(round_axis, lo, hi, color=COLORS_MODELS[model],
                                alpha=0.15, linewidth=0, zorder=style['zorder'] - 1)
            line, = ax.plot(round_axis, mean,
                   marker=style['marker'], label=MODEL_ALIASES[model],
                   linewidth=style['lw'], markersize=style['ms'],
                   markevery=model_markevery(model, len(round_axis), n_markers=6),
                   color=COLORS_MODELS[model], zorder=style['zorder'])
            apply_line_style(line, model)

        # If no data was plotted, show "No Data" message
        if not has_data:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.set_xlabel('Round', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            tick_step = max(50, int(np.ceil(max_round_seen / 500.0)) * 50)
            ax.set_xticks(np.arange(tick_step, max_round_seen + 1, tick_step))
            ax.set_xlim(0, max_round_seen)
            ax.set_ylabel(param_label, fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
            ax.legend(loc='best', fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL)
            ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)

        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        filename = f"{param_col}_{service_class}.png"
        plt.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight')
        print(f"  [DONE] {filename}")
        plt.close()

# ============================================================================
# SECTION 2: PRIORITY 2 - PER-DEVICE BATTERY DRAIN (averaged per round)
# ============================================================================
print("\n[SECTION 2] Priority 2 - Per-Device Battery Drain (one plot per device, all models)")
print("            Showing how each model trains battery drain (normalized to device lifecycle)")

# Get device types from all models (ensures all device types are included)
device_types = set()
for df in all_models_data.values():
    if 'device_type' in df.columns:
        device_types.update(df['device_type'].unique())
device_types = sorted(device_types)

for device_type in device_types:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)
    plotted = False

    for model in models:
        if model not in all_models_data:
            continue

        df = all_models_data[model].copy()

        # Filter by device type only (all service classes combined)
        df_filtered = df[df['device_type'] == device_type].copy()

        # Check if device_battery_ratio exists
        if 'device_battery_ratio' not in df_filtered.columns:
            continue

        df_clean = df_filtered.dropna(subset=['round', 'device_id', 'device_battery_ratio']).copy()

        if len(df_clean) == 0:
            continue

        # ALIGN BY DEVICE LIFECYCLE:
        # For each device instance, align observations to its first active round
        df_clean = df_clean.sort_values(['device_id', 'round'])

        # Find first round for each device
        first_round_per_device = df_clean.groupby('device_id')['round'].min()

        # Add normalized position: position = round - first_round + 1
        df_clean['device_first_round'] = df_clean['device_id'].map(first_round_per_device)
        df_clean['position'] = df_clean['round'] - df_clean['device_first_round'] + 1

        # Plot the physical state of charge. The old first-sample normalization
        # forced every device to start at 100% and could make real depletion
        # look flat. Prefer after/capacity from the CSV, with the reported ratio
        # retained as a fallback for older result files.
        reported_percent = df_clean['device_battery_ratio'] * 100.0
        capacity = df_clean.get('battery_capacity_j', pd.Series(np.nan, index=df_clean.index))
        battery_after = df_clean.get('device_battery_after_j', pd.Series(np.nan, index=df_clean.index))
        physical_percent = reported_percent.copy()
        has_physical_state = capacity.gt(0) & battery_after.notna()
        physical_percent.loc[has_physical_state] = (
            battery_after.loc[has_physical_state] / capacity.loc[has_physical_state]
        ) * 100.0
        df_clean['lifecycle_battery_percent'] = physical_percent.clip(lower=0.0, upper=100.0)

        battery_by_position = df_clean.groupby('position')['lifecycle_battery_percent'].agg(['mean', 'std', 'count'])
        battery_by_position['battery_percent'] = battery_by_position['mean']

        first_empty_position = (
            df_clean[df_clean['lifecycle_battery_percent'].le(0.01)]
            .groupby('device_id')['position']
            .min()
        )
        median_empty_position = first_empty_position.median() if not first_empty_position.empty else np.nan
        instance_count = int(df_clean['device_id'].nunique())
        depletion_label = f", empty~{median_empty_position:.0f}" if pd.notna(median_empty_position) else ""

        # Plot the average battery drain line for this model
        style = model_style(model)
        line, = ax.plot(battery_by_position.index, battery_by_position['battery_percent'],
               marker=style['marker'], label=f"{MODEL_ALIASES[model]} (n={instance_count}{depletion_label})",
               linewidth=DEVICE_LINEWIDTH if not style['halo'] else DEVICE_LINEWIDTH + 0.8,
               markersize=DEVICE_MARKERSIZE,
               markevery=model_markevery(model, len(battery_by_position)),
               color=COLORS_MODELS[model], alpha=DEVICE_LINE_ALPHA,
               zorder=style['zorder'])
        apply_line_style(line, model)

        if pd.notna(median_empty_position):
            ax.scatter(
                [median_empty_position], [0.0], marker='x', s=36,
                color=COLORS_MODELS[model], zorder=5,
            )

        # Add shaded area for +/-1 std dev (increased opacity for better visibility)
        battery_std = battery_by_position['std'].fillna(0.0)
        ax.fill_between(battery_by_position.index,
                       (battery_by_position['mean'] - battery_std).clip(lower=0.0),
                       (battery_by_position['mean'] + battery_std).clip(upper=100.0),
                       color=COLORS_MODELS[model], alpha=DEVICE_BAND_ALPHA, zorder=1)
        plotted = True

    filename = f"{device_type}_battery_drain_all_models.png"
    if not plotted:
        stale = output_dir / filename
        if stale.exists():
            stale.unlink()
        plt.close(fig)
        print(f"  [SKIP] {filename} (no battery data)")
        continue

    ax.set_xlabel('Device Lifecycle Position', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
    ax.set_ylabel('Battery Level (%)', fontsize=FONTSIZE_AXIS_LABEL, fontweight='bold')
    ax.set_ylim([-5, 110])
    ax.axhline(y=100, color='#cccccc', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axhline(y=0, color='#cccccc', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.set_facecolor('white')
    ax.legend(loc='best', fontsize=FONTSIZE_LEGEND, framealpha=LEGEND_FRAMEALPHA, ncol=LEGEND_NCOL, title='Model (n instances)')
    ax.grid(True, alpha=GRID_ALPHA, linestyle=GRID_LINESTYLE, linewidth=GRID_LINEWIDTH)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"  [DONE] {filename}")
    plt.close()


# ============================================================================
# SECTION 3: PRIORITY 3 - COMPUTING ANALYSIS BY SERVICE CLASS (3 plots)
# ============================================================================
print("\n[SECTION 3] Priority 3 - Computing Analysis (3 service classes)")

# Use first model for computing analysis
if 'dqn' in all_models_data:
    df_compute = all_models_data['dqn'].copy()

    # Categorize devices
    onboard_compute_devices = ['drone', 'connected_car', 'emergency_vehicle', 'traffic_controller']

    for service_class in service_classes:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)

        df_filtered = df_compute[df_compute['service_class'] == service_class].copy()
        df_filtered = df_filtered.dropna(subset=['device_local_compute_energy_j', 'round'])

        df_filtered['compute_type'] = df_filtered['device_type'].apply(
            lambda x: 'Onboard Processing' if x in onboard_compute_devices else 'Non-Onboard (Offloaded)'
        )

        # Create round bins
        df_filtered['round_bin'] = pd.cut(df_filtered['round'],
                                         bins=[0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
                                         labels=['R1-100', 'R101-200', 'R201-300', 'R301-400', 'R401-500',
                                                'R501-600', 'R601-700', 'R701-800', 'R801-900', 'R901-1000'])

        # Create box plots manually
        round_bins = sorted(df_filtered['round_bin'].dropna().unique())
        compute_types = sorted(df_filtered['compute_type'].unique())

        positions = []
        labels_list = []
        colors_list = []
        data_to_plot = []
        pos = 0

        for i, round_bin in enumerate(round_bins):
            for j, compute_type in enumerate(compute_types):
                subset = df_filtered[(df_filtered['round_bin'] == round_bin) & (df_filtered['compute_type'] == compute_type)]
                if len(subset) > 0:
                    data_to_plot.append(subset['device_local_compute_energy_j'].values)
                    positions.append(pos)
                    labels_list.append(f"{round_bin}\n{compute_type.split()[0]}")
                    colors_list.append('#e34948' if compute_type == 'Onboard Processing' else '#1baf7a')
                    pos += 1
            pos += 0.5

        if data_to_plot:
            bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6, patch_artist=True)

            for patch, color in zip(bp['boxes'], colors_list):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.set_ylabel('Local Compute Energy (J)', fontsize=12, fontweight='bold')
            ax.set_title(f'Onboard vs Non-Onboard Computing - {service_class} Service Class',
                        fontsize=14, fontweight='bold', pad=20)
            ax.grid(True, alpha=0.3, axis='y')

            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='#e34948', label='Onboard Processing', alpha=0.7),
                             Patch(facecolor='#1baf7a', label='Non-Onboard (Offloaded)', alpha=0.7)]
            ax.legend(handles=legend_elements, fontsize=10)

        plt.tight_layout()
        filename = f"03_priority3_computing_{service_class}.png"
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
        print(f"  [DONE] {filename}")
        plt.close()

# ============================================================================
# SECTION 4: SUMMARY STATISTICS
# ============================================================================
print("\n[SECTION 4] Creating summary statistics...")

summary_file = output_dir / "00_SUMMARY_STATISTICS.txt"
with open(summary_file, 'w') as f:
    f.write("=" * 120 + "\n")
    f.write("ENERGY PLOTTER - SUMMARY STATISTICS (Service-Class & Device-Model Analysis)\n")
    f.write("=" * 120 + "\n\n")

    for model in models:
        if model not in all_models_data:
            continue

        df = all_models_data[model]
        f.write(f"\nMODEL: {model.upper()}\n")
        f.write("-" * 120 + "\n")
        f.write(f"  Total Tasks: {len(df):,}\n")
        f.write(f"  Total Rounds: {df['round'].max():.0f}\n\n")

        for service_class in service_classes:
            df_filtered = df[df['service_class'] == service_class]
            f.write(f"  {service_class} Service Class:\n")
            f.write(f"    - Tasks: {len(df_filtered):,}\n")

            if 'device_battery_ratio' in df.columns:
                f.write(f"    - Avg Battery Ratio: {df_filtered['device_battery_ratio'].mean():.4f}\n")
            if 'battery_draw_j' in df.columns:
                f.write(f"    - Avg Battery Draw: {df_filtered['battery_draw_j'].mean():.6f} J/task\n")
            if 'total_energy_j' in df.columns:
                f.write(f"    - Avg Total Energy: {df_filtered['total_energy_j'].mean():.6f} J/task\n")
            f.write("\n")

print(f"  [DONE] Summary statistics")

print("\n" + "=" * 120)
print(f"ALL PLOTS GENERATED IN: {output_dir}")
print("=" * 120)
print(f"""
PLOT SUMMARY:
  [1] Priority 1 - Multi-Model Comparison (18 plots) **RESTORED**
      - 6 metrics x 3 service classes (URLLC, mMTC, eMBB)
      - Battery ratio, battery draw, TX energy, compute energy, total energy, server energy
      - Shows how each model (DQN, PPO, A2C, etc.) performs over batches of rounds

  [2] Priority 2 - Per-Device Battery Drain ({len(device_types)} plots) **REVISED**
      - ONE plot per device type showing ALL models
      - Each model as separate line (6 models: DQN, Double DQN, PPO, A2C, Q-Learning, Random)
      - Physical battery state of charge; lifecycle position aligns late-joining devices
      - Position 1 = first round for each device instance
      - Shaded area = +/-1 standard deviation
      - Legend shows instance count and median empty-battery lifecycle position
      - Shows how each model trains battery drain strategy

  [3] Priority 3 - Computing Analysis (3 plots)
      - Onboard vs Non-Onboard processing by service class

TOTAL PLOTS: {18 + len(device_types) + 3} possible visualizations
TOTAL FILES: {18 + len(device_types) + 3 + 1} possible files (empty battery plots skipped)
""")

print("\nAnalysis complete!")

# Supportive campaign visualization

This package contains plots that summarize several seeds after simulation output has
been written. It does not participate in action selection, reward calculation, network
execution, or learning updates.

## Automatic behavior

For a multi-seed training or evaluation campaign, the parent launcher:

1. generates one model's aggregate figures after every configured seed for that model
   has completed;
2. generates the all-model main-reward comparison after the campaign has completed; and
3. writes `plot_manifest.json` beside the generated figures.

Parallel workers never generate shared aggregate plots. This prevents partially written
figures and worker-to-worker overwrites.

## Output location

Source code lives here. Generated figures remain with their experiment data:

```text
output/<phase>/plots/
├── by_model/<model>/
└── comparison/all_models_main_reward.png
```

Keeping generated results outside `visualization/` prevents research artifacts from
being confused with simulator source code.

## Manual regeneration

```text
python -m visualization.supportive.plot_training_results output/exploration
python -m visualization.supportive.plot_training_results output/evaluation
```

Use `--window <rounds>` to change only the display smoothing; raw CSV data is never
modified.

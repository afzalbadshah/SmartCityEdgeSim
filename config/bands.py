"""
6G band profiles (Increment 1 / Task 27 — config side).

STATUS: provisional scaffold. DATA ONLY; not yet wired into channel math. It exists
so a researcher can pick or add a band from ONE place (the two-change-point design,
see llm_collab/6G_ARCHITECTURE.md). It will be consumed by the 6G ChannelModel via
the ChannelRequest/ChannelResult seam once Codex's Task 26/28 land.

Ownership: Claude (6G band DATA). No channel FORMULAS here — those belong to the
ChannelModel implementation (sequenced hand-off with Codex, per
llm_collab/IMPLEMENTATION_CONTRACT.md §1/§4). This file holds only per-band
PARAMETERS.

UNITS: conform to the frozen canonical units in llm_collab/IMPLEMENTATION_CONTRACT.md
§2 — SI base units with explicit suffixes. Frequencies/bandwidths are in Hz (NOT
GHz/MHz), distances in metres, probabilities as unitless ratios in [0,1], signal
levels in dB/dBm. (GHz/MHz equivalents are shown only in comments for readability.)

Provenance: typical 3GPP TR 38.901-style / 6G-literature figures chosen to give the
correct ORDERING across bands (higher band -> more bandwidth, higher beamforming
gain, higher path loss, more blockage). Calibration targets, not measured constants;
a researcher overrides them here without touching code. FR1 mirrors the existing
config.SIGNAL block so ACTIVE_BAND="FR1" reproduces today's 5G results (regression
anchor).
"""

# Default band for a run. "FR1" == current 5G baseline (regression anchor).
ACTIVE_BAND = "FR1"

# Per-band radio PARAMETERS. Consumed by the 6G ChannelModel (path loss -> RSSI ->
# SINR -> achievable rate_bps) once the seam is integrated.
#
# PATH-LOSS CONVENTION (see llm_collab/CHANNEL_FORMULA_SPEC.md §6): reference_loss_db
# is the frequency-INDEPENDENT anchor at 1 m at the 1 GHz reference (30 dB, legacy
# value). Per-band frequency loss is added by the model's 20*log10(f/f_ref) term, so
# every band uses the SAME 30 dB anchor; higher-band loss then comes from frequency
# + path-loss exponent + blockage + molecular absorption. Using a higher per-band
# anchor here AND the frequency term would double-count frequency.
BAND_PROFILES = {
    # -- 5G sub-6 mid-band. Mirrors config.SIGNAL for back-compatibility. --------
    "FR1": {
        "generation": "5G",
        "carrier_frequency_hz": 3.5e9,        # 3.5 GHz
        "bandwidth_hz": 20.0e6,               # 20 MHz
        "path_loss_exponent_los": 2.8,        # legacy single-exponent model uses this
        "path_loss_exponent_nlos": 2.8,       # equal => no LoS/NLoS split (matches SIGNAL)
        "reference_distance_m": 1.0,
        "reference_loss_db": 30.0,
        "noise_figure_db": 7.0,
        "shadowing_std_db": 8.0,
        "fading_model": "rayleigh",
        "beamforming_gain_dbi": 0.0,          # single antenna, no array gain
        "blockage_probability": 0.0,          # no blockage model at FR1
        "molecular_absorption_db_per_m": 0.0,
        "rx_sensitivity_dbm": -100.0,
        "link_efficiency_ratio": 0.75,
        "default_tx_power_dbm": 23.0,
    },
    # -- 6G upper-mid-band ("FR3", ~7-24 GHz). ----------------------------------
    "FR3": {
        "generation": "6G",
        "carrier_frequency_hz": 13.0e9,       # 13 GHz
        "bandwidth_hz": 100.0e6,              # 100 MHz
        "path_loss_exponent_los": 2.2,
        "path_loss_exponent_nlos": 3.0,
        "reference_distance_m": 1.0,
        "reference_loss_db": 30.0,            # anchor @1 m @1 GHz; freq loss via 20log10(f/f_ref)
        "noise_figure_db": 7.0,
        "shadowing_std_db": 7.0,
        "fading_model": "rician",
        "beamforming_gain_dbi": 8.0,
        "blockage_probability": 0.10,
        "molecular_absorption_db_per_m": 0.0,
        "rx_sensitivity_dbm": -100.0,
        "link_efficiency_ratio": 0.75,
        "default_tx_power_dbm": 23.0,
    },
    # -- 6G mmWave (~24-100 GHz). -----------------------------------------------
    "mmWave": {
        "generation": "6G",
        "carrier_frequency_hz": 28.0e9,       # 28 GHz
        "bandwidth_hz": 400.0e6,             # 400 MHz
        "path_loss_exponent_los": 2.0,
        "path_loss_exponent_nlos": 3.3,
        "reference_distance_m": 1.0,
        "reference_loss_db": 30.0,           # anchor @1 m @1 GHz; freq loss via 20log10(f/f_ref)
        "noise_figure_db": 8.0,
        "shadowing_std_db": 6.0,             # tight beams reduce shadow spread
        "fading_model": "rician",
        "beamforming_gain_dbi": 18.0,        # massive-MIMO beam gain makes mmWave viable
        "blockage_probability": 0.30,        # blockage-dominated
        "molecular_absorption_db_per_m": 0.0,
        "rx_sensitivity_dbm": -95.0,
        "link_efficiency_ratio": 0.70,
        "default_tx_power_dbm": 23.0,
    },
    # -- 6G sub-THz (~100-300 GHz). The future-facing headline band. ------------
    "subTHz": {
        "generation": "6G",
        "carrier_frequency_hz": 140.0e9,      # 140 GHz
        "bandwidth_hz": 2.0e9,               # 2 GHz (multi-GHz channels)
        "path_loss_exponent_los": 2.0,
        "path_loss_exponent_nlos": 3.5,
        "reference_distance_m": 1.0,
        "reference_loss_db": 30.0,           # anchor @1 m @1 GHz; freq loss via 20log10(f/f_ref)
        "noise_figure_db": 10.0,
        "shadowing_std_db": 5.0,
        "fading_model": "rician",
        "beamforming_gain_dbi": 25.0,        # ultra-massive MIMO / very narrow beams
        "blockage_probability": 0.45,
        "molecular_absorption_db_per_m": 0.01,  # 10 dB/km distance-dependent absorption
        "rx_sensitivity_dbm": -90.0,
        "link_efficiency_ratio": 0.65,
        "default_tx_power_dbm": 23.0,
    },
}


def get_band(name=None):
    """Return the parameter dict for a band (defaults to ACTIVE_BAND).

    Pure lookup, no side effects. Raises KeyError listing valid bands if unknown, so
    a misconfigured experiment fails loudly rather than silently using a wrong band.
    """
    key = name or ACTIVE_BAND
    if key not in BAND_PROFILES:
        raise KeyError(
            f"Unknown band {key!r}. Valid bands: {sorted(BAND_PROFILES)}"
        )
    return BAND_PROFILES[key]


import math
import random
import statistics

# Core config objects
from config.config import SERVER_CONFIG, WORKLOAD
# Mobility config may not exist in older trees; fall back to disabled.
try:
    from config.config import MOBILITY_CONFIG
except Exception:
    MOBILITY_CONFIG = {"enabled": False}

# Access constants like OB/VE_PROP_DELAY_MS, WIRELESS_PROP_SPEED, etc.
import config.config as cfg

from metrics.cost import linear_cost as _linear_cost
from metrics.cost import sum_costs as _sum_costs
from metrics.delay import propagation_delay_s as _propagation_delay_s
from metrics.delay import serialization_delay_s as _serialization_delay_s
from metrics.delay import sum_delay_components_s as _sum_delay_components_s
from metrics.energy import energy_from_power_duration_j as _energy_from_power_duration_j
from metrics.channel import (
    aggregate_interference_power_dbm as _aggregate_interference_power_dbm,
    coverage_radius_m as _coverage_radius_m,
    dbm_to_mw as _dbm_to_mw,
    log_distance_path_loss_db as _log_distance_path_loss_db,
    mw_to_dbm as _mw_to_dbm,
    received_power_dbm as _received_power_dbm,
    sample_shadowing_db as _sample_shadowing_db,
    sample_small_scale_fading_db as _sample_small_scale_fading_db,
    shannon_achievable_rate_bps as _shannon_achievable_rate_bps,
    signal_to_interference_noise_ratio_db as _signal_to_interference_noise_ratio_db,
    signal_to_noise_ratio_db as _signal_to_noise_ratio_db,
    thermal_noise_power_dbm as _thermal_noise_power_dbm,
)

# Radio channel model block (log-distance path loss + shadowing/fading).
# Falls back to DriveNetSim-equivalent defaults if SIGNAL isn't defined yet.
SIGNAL = getattr(cfg, "SIGNAL", {
    "tx_power_dbm": 23.0,
    "path_loss_exponent": 2.8,
    "reference_distance": 1.0,
    "reference_loss_db": 30.0,
    "reference_frequency_ghz": 1.0,
    "frequency_ghz": 3.5,
    "bandwidth_mhz": 20.0,
    "noise_power_dbm_per_hz": -174.0,
    "noise_figure_db": 7.0,
    "shadowing_std_db": 8.0,
    "fading_model": "rayleigh",
    "interference_margin_db": 3.0,
    "rx_sensitivity_dbm": -100.0,
})

# ------------------------------------------------------------------
# Utility
# ------------------------------------------------------------------

_DECIMAL_BYTES_PER_KB = 1000.0
_BITS_PER_KILOBIT = 1000.0
_BITS_PER_MEGABIT = 1_000_000.0
_MILLISECONDS_PER_SECOND = 1000.0


def _legacy_decimal_kb_to_bytes(data_kb) -> int:
    """Convert legacy decimal kilobytes to the nearest whole byte."""

    value = float(data_kb)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("data_kb must be a finite non-negative number")
    return int(round(value * _DECIMAL_BYTES_PER_KB))


def _legacy_duration_ms_to_s(duration_ms) -> float:
    """Convert a legacy millisecond duration to canonical seconds."""

    value = float(duration_ms or 0.0)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("duration_ms must be a finite non-negative number")
    return value / _MILLISECONDS_PER_SECOND


def _duration_s_to_legacy_ms(duration_s: float) -> float:
    """Convert a canonical duration to the legacy millisecond boundary."""

    return float(duration_s) * _MILLISECONDS_PER_SECOND

def extract_base_layer(layer_name: str) -> str:
    """
    Turn labels like 'MEC_1' or 'Metro-3' into 'MEC' / 'Metro' / 'Cloud'.
    If no delimiter, return as-is.
    """
    if not isinstance(layer_name, str):
        return str(layer_name)
    name_u = layer_name.replace('-', '_').upper()
    if name_u.startswith("UAV_BS") or name_u.startswith("UAVBS"):
        return "UAV_BS"
    head = layer_name.replace('-', '_').split('_')[0]
    head_u = head.upper()
    if head_u.startswith("MEC"):    return "MEC"
    if head_u.startswith("Metro"):   return "Metro"
    if head_u.startswith("CLOUD"):   return "Cloud"
    return head

# ------------------------------------------------------------------
# Cost Metrics
# ------------------------------------------------------------------

def calculate_transmission_cost(data_kb, tx_rate):
    """Return legacy transmission cost while delegating the cost formula."""

    return round(
        _linear_cost(
            measured_quantity=float(data_kb),
            price_per_unit=float(tx_rate),
        ),
        4,
    )

def calculate_processing_cost(cpu_demand, processing_rate):
    """Return legacy processing cost while delegating the cost formula."""

    return round(
        _linear_cost(
            measured_quantity=float(cpu_demand),
            price_per_unit=float(processing_rate),
        ),
        6,
    )

def calculate_total_cost(data_kb, cpu_demand, tx_rate, proc_rate):
    """Return the legacy rounded sum of transmission and processing cost."""

    tx_cost   = calculate_transmission_cost(data_kb, tx_rate)
    proc_cost = calculate_processing_cost(cpu_demand, proc_rate)
    return round(_sum_costs(tx_cost, proc_cost), 4)

# ------------------------------------------------------------------
# Delay helpers (mobility-aware)
# ------------------------------------------------------------------

def _wireless_delay_ms(distance_m: float) -> float:
    """
    Vehicle <-> Base Station hop delay (ms).
    """
    c_air   = float(getattr(cfg, "WIRELESS_PROP_SPEED", 3.0e8))   # m/s
    scale_w = float(getattr(cfg, "WIRELESS_DELAY_SCALE", 1.0))    # unitless
    base_ms = _duration_s_to_legacy_ms(
        _propagation_delay_s(
            distance_m=float(distance_m),
            propagation_speed_m_s=c_air,
        )
    )
    base_ms *= scale_w
    #print(f"Wireless delay for {distance_m} m: {base_ms} ms")
    return base_ms

def _wired_delay_ms(distance_m: float) -> float:
    """
    Base Station <-> Cloud hop delay (ms).
    """
    c_fiber = float(getattr(cfg, "WIRED_PROP_SPEED", 2.0e8))      # m/s
    scale_l = float(getattr(cfg, "WIRED_DELAY_SCALE", 1.0))       # unitless
    base_ms = _duration_s_to_legacy_ms(
        _propagation_delay_s(
            distance_m=float(distance_m),
            propagation_speed_m_s=c_fiber,
        )
    )
    #print(f"Wired delay for {distance_m} m: {base_ms} ms")
    return base_ms * scale_l

# ------------------------------------------------------------------
# Delay Metrics
# ------------------------------------------------------------------

def _wireless_hop_params(base, task):
    """
    (distance_m, path_loss_exponent, interference_dbm) for a tier's device
    <-> access-point wireless hop. UAV_BS is a direct aerial link (own live
    distance + air-ground exponent); MEC/Metro/Cloud all share the same
    wireless entry hop (device -> nearest ground MEC acting as AP), same
    convention used by calculate_propagation_delay() and the handover
    scheduler's own RSSI computation -- one distance/exponent model per
    physical link, not three diverging ones.
    """
    if base == "UAV_BS":
        distance_m = float(getattr(task, "distance_to_uav_bs",
                            SERVER_CONFIG.get("UAV_BS", {}).get("distance", 1500.0)) or 0.0)
        exponent = air_ground_path_loss_exponent()
    else:
        distance_m = float(getattr(task, "distance_to_bs",
                            SERVER_CONFIG.get("MEC", {}).get("distance", 2000.0)) or 0.0)
        exponent = None
    # Reuse the interference figure the handover scheduler already computed
    # this round for the device's serving cell (see
    # mobility/handover_scheduler.py::select_server ->
    # core/simulator.py: task.interference_dbm) rather than recomputing a
    # second, potentially-diverging interference estimate here.
    interference_dbm = getattr(task, "interference_dbm", None)
    try:
        interference_dbm = float(interference_dbm) if interference_dbm not in (None, "") else None
    except (TypeError, ValueError):
        interference_dbm = None
    return distance_m, exponent, interference_dbm


def estimate_wireless_link_capacity_mbps(distance_m, path_loss_exponent=None, bandwidth_mhz=None, interference_dbm=None):
    """
    Shannon-capacity estimate (Mbps) for a single wireless hop (device <->
    serving access point). Replaces the old assumption that a tier's static
    SERVER_CONFIG[...]['bandwidth'] value IS the delivered rate: a real
    link's delivered rate is capped by its actual channel quality --
    distance-based path loss sets RX power, thermal noise plus co-channel
    interference set the floor, and log2(1+SINR) sets the achievable
    spectral efficiency. Mirrors DriveNetSim's
    estimate_wireless_link_capacity_mbps(), reusing SmartCity's own (already
    more rigorous) noise/interference/SINR functions instead of porting
    DriveNetSim's simpler fixed-margin interference proxy.

    Uses include_fading=False (large-scale path loss only), same as
    DriveNetSim's own capacity function and same convention as
    _rssi_large_scale_dbm() elsewhere in this module: fast Rayleigh/Rician
    fading is a per-symbol-duration phenomenon that real links ride out via
    retransmission/link adaptation, not something a discrete per-task delay
    figure should re-sample on every call -- doing so let occasional deep
    fades collapse capacity near zero and produce multi-second delay
    spikes for a single unlucky draw. Shadowing/fading realism is still
    reflected in the per-task *reported* RSSI/SINR (task.chosen_rssi_dbm
    etc., computed with include_fading=True by the handover scheduler) --
    exactly DriveNetSim's own "stable for decisions, +fading for KPIs" split.
    """
    bandwidth_hz = max(float(bandwidth_mhz if bandwidth_mhz is not None else SIGNAL.get("bandwidth_mhz", 20.0)) * 1e6, 1.0)
    rssi_dbm = calculate_rssi_dbm(distance_m, include_fading=False, path_loss_exponent=path_loss_exponent)
    noise_dbm = calculate_noise_power_dbm()
    if interference_dbm is None:
        sinr_db = calculate_snr_db(rssi_dbm, noise_dbm=noise_dbm)
    else:
        sinr_db = calculate_sinr_db(rssi_dbm, float(interference_dbm), noise_dbm=noise_dbm)
    link_efficiency = min(max(float(SIGNAL.get("link_efficiency", 0.75)), 0.05), 1.0)
    capacity_mbps = _shannon_achievable_rate_bps(
        allocated_bandwidth_hz=bandwidth_hz,
        sinr_db=sinr_db,
        link_efficiency_ratio=link_efficiency,
    ) / 1e6
    return max(capacity_mbps, 1e-6)


def calculate_wireless_transmission_delay(data_kb, distance_m, path_loss_exponent=None, bandwidth_mhz=None, interference_dbm=None):
    """Return wireless serialization delay in legacy milliseconds.

    Legacy decimal KB and Mbps are converted to bytes and bit/s before the
    canonical serialization formula is called. This explicit conversion fixes
    the former factor-of-1000 under-reporting defect.
    """

    capacity_mbps = estimate_wireless_link_capacity_mbps(
        distance_m, path_loss_exponent=path_loss_exponent, bandwidth_mhz=bandwidth_mhz, interference_dbm=interference_dbm,
    )
    delay_s = _serialization_delay_s(
        data_bytes=_legacy_decimal_kb_to_bytes(data_kb),
        bit_rate_bps=float(capacity_mbps) * _BITS_PER_MEGABIT,
    )
    return _duration_s_to_legacy_ms(delay_s)


def transmission_components_ms(data_kb, layer_name, task=None):
    """
    (tx_wireless_ms, tx_wired_ms) for one task's transmission over
    `layer_name`. Wireless segment: SINR-aware Shannon capacity (see
    estimate_wireless_link_capacity_mbps) -- a poor-signal device now really
    does take longer to move the same bytes. Wired segment (Metro/Cloud
    backhaul only): unaffected by SINR (it's fiber), so it keeps the
    original static-bandwidth formula, just scoped to the backhaul hop
    instead of being misapplied to the whole path the way the old flat
    calculate_transmission_delay() did.
    """
    base = extract_base_layer(layer_name)
    if task is None:
        # No mobility context (unit call / legacy caller) -- fall back to
        # the tier's nominal distance so the function stays callable
        # stand-alone, same fallback convention as calculate_propagation_delay.
        if base == "UAV_BS":
            distance_m = float(SERVER_CONFIG.get("UAV_BS", {}).get("distance", 1500.0))
            exponent = air_ground_path_loss_exponent()
        else:
            distance_m = float(SERVER_CONFIG.get("MEC", {}).get("distance", 2000.0))
            exponent = None
        interference_dbm = None
    else:
        distance_m, exponent, interference_dbm = _wireless_hop_params(base, task)

    tx_wireless_ms = calculate_wireless_transmission_delay(
        data_kb, distance_m, path_loss_exponent=exponent, interference_dbm=interference_dbm,
    )

    tx_wired_ms = 0.0
    if base in ("Metro", "Cloud"):
        backhaul_kbps = float(SERVER_CONFIG[base]["bandwidth"])
        tx_wired_ms = _duration_s_to_legacy_ms(
            _serialization_delay_s(
                data_bytes=_legacy_decimal_kb_to_bytes(data_kb),
                bit_rate_bps=backhaul_kbps * _BITS_PER_KILOBIT,
            )
        )

    return tx_wireless_ms, tx_wired_ms


def calculate_transmission_delay(data_kb, layer_name, task=None):
    """
    Total transmission delay (ms) = wireless hop (SINR-aware Shannon
    capacity) + wired backhaul hop (Metro/Cloud only, fixed-line rate).
    """
    tx_wireless_ms, tx_wired_ms = transmission_components_ms(data_kb, layer_name, task=task)
    return tx_wireless_ms + tx_wired_ms


def propagation_components_ms(layer_name, task=None):
    """
    (onboard_ms, wireless_ms, wired_ms) breakdown of propagation delay.
    Propagation delay is genuinely just speed-of-light-over-distance --
    unlike transmission delay, it does NOT depend on SINR -- so this keeps
    the original formulas, just split into reportable components instead of
    a single fused scalar.
    """
    base = extract_base_layer(layer_name)

    # Legacy path
    if not bool(MOBILITY_CONFIG.get("enabled", False)):
        distance_m = float(SERVER_CONFIG[base]["distance"])
        propagation_s = _propagation_delay_s(
            distance_m=distance_m,
            propagation_speed_m_s=2.0e8,
        )
        return 0.0, round(_duration_s_to_legacy_ms(propagation_s), 4), 0.0

    # Mobility-aware path
    onboard_ms = float(getattr(cfg, "OB_PROP_DELAY_MS",     # was VE_PROP_DELAY_MS
                               getattr(cfg, "VE_PROP_DELAY_MS", 0.20)))

    # Always include the device's wireless hop when a BS is involved. UAV_BS
    # is its own direct radio link (device -> aerial UAV), not routed via the
    # ground MEC, so it uses the device's distance to the nearest UAV_BS
    # rather than distance_to_bs (which is distance to the serving ground MEC).
    wireless_ms = 0.0
    if base == "UAV_BS":
        dist_uav = float(getattr(task, "distance_to_uav_bs",
                          SERVER_CONFIG.get("UAV_BS", {}).get("distance", 1500.0)) or 0.0)
        wireless_ms = _wireless_delay_ms(dist_uav)
    elif base in ("MEC", "Metro", "Cloud"):
        dist_bs = float(getattr(task, "distance_to_bs",
                        SERVER_CONFIG.get("MEC", {}).get("distance", 2000.0)) or 0.0)
        wireless_ms = _wireless_delay_ms(dist_bs)

    # Backbone hop: Metro (BS -> Metro aggregation node) and Cloud (BS ->
    # Metro -> Cloud, or a direct long-haul distance if no Metro leg is
    # configured) both involve a real wired segment beyond the wireless
    # entry hop -- MEC/UAV_BS terminate at the access point itself, so they
    # get none.
    wired_ms = 0.0
    if base == "Metro":
        d_backbone = float(getattr(cfg, "BS_METRO_DISTANCE_M", SERVER_CONFIG.get("Metro", {}).get("distance", 10_000.0)))
        wired_ms = _wired_delay_ms(d_backbone)
    elif base == "Cloud":
        d_backbone = float(getattr(cfg, "BS_CLOUD_DISTANCE_M", 50_000.0))
        wired_ms = _wired_delay_ms(d_backbone)

    return onboard_ms, wireless_ms, wired_ms


def calculate_propagation_delay(layer_name, task=None):
    onboard_ms, wireless_ms, wired_ms = propagation_components_ms(layer_name, task=task)
    return round(onboard_ms + wireless_ms + wired_ms, 4)


def calculate_total_delay(data_kb, layer_name, task=None):
    """
    Total delay (ms) = transmission + propagation
    (task is optional, only needed if mobility is enabled and distance_to_bs is used)
    """
    tx_delay   = calculate_transmission_delay(data_kb, layer_name, task=task)
    prop_delay = calculate_propagation_delay(layer_name, task=task)
    total_s = _sum_delay_components_s(
        _legacy_duration_ms_to_s(tx_delay),
        _legacy_duration_ms_to_s(prop_delay),
    )
    return round(_duration_s_to_legacy_ms(total_s), 4)

# ------------------------------------------------------------------
# Energy Metrics
# ------------------------------------------------------------------
# ---------- Wireless distance helper (device → nearest MEC/WP) ----------
def _euclid(ax: float, ay: float, bx: float, by: float) -> float:
    dx = float(ax) - float(bx)
    dy = float(ay) - float(by)
    return math.hypot(dx, dy)

def _euclid3d(ax: float, ay: float, az: float, bx: float, by: float, bz: float) -> float:
    """3D distance -- for any link where either endpoint has real altitude
    (task-generating UAVs, UAV-BS), where the 2D-only _euclid() understates
    the true (and RF-relevant) separation."""
    dx = float(ax) - float(bx)
    dy = float(ay) - float(by)
    dz = float(az) - float(bz)
    return math.sqrt(dx * dx + dy * dy + dz * dz)

def _device_xy(task):
    if task is None:
        return 0.0, 0.0
    for kx, ky in (("x","y"), ("px","py"), ("pos_x","pos_y")):
        if hasattr(task, kx) and hasattr(task, ky):
            return float(getattr(task, kx)), float(getattr(task, ky))
    dev = getattr(task, "device", None)
    if dev is not None and hasattr(dev, "x") and hasattr(dev, "y"):
        return float(dev.x), float(dev.y)
    return 0.0, 0.0

def _nearest_mec_xy_for_device(dx: float, dy: float):
    mec_positions = SERVER_CONFIG.get("MEC", {}).get("positions", [])
    if not mec_positions:
        return 0.0, 0.0
    bx, by = min(mec_positions, key=lambda p: _euclid(dx, dy, p[0], p[1]))
    return float(bx), float(by)

def _wireless_distance_m(layer_name: str, task=None) -> float:
    """
    Distance of the *device* to its serving wireless point (nearest MEC).
    We intentionally do NOT use the old fixed 'distance' fields.
    """
    dx, dy = _device_xy(task)
    bx, by = _nearest_mec_xy_for_device(dx, dy)
    return _euclid(dx, dy, bx, by)

# ---------- Energy (device-side; uses wireless distance only) ----------
def calculate_energy_consumption(data_kb, base_energy_rate, distance_m, minor_distance_rate):
    energy_per_kb = float(base_energy_rate) + float(distance_m) * float(minor_distance_rate)
    return round(float(data_kb) * energy_per_kb, 6)

# Signatures unchanged; task is optional for backward compatibility.
def calculate_MEC_energy(data_kb, task=None):
    d_wireless = _wireless_distance_m("MEC_1", task)   # layer_name not used; keep API shape
    return calculate_energy_consumption(data_kb, 0.0000015, d_wireless, 0.000000001)

def calculate_Metro_energy(data_kb, task=None):
    d_wireless = _wireless_distance_m("Metro_1", task)
    return calculate_energy_consumption(data_kb, 0.0000030, d_wireless, 0.000000001)

def calculate_cloud_energy(data_kb, task=None):
    d_wireless = _wireless_distance_m("Cloud_1", task)
    return calculate_energy_consumption(data_kb, 0.0000050, d_wireless, 0.000000001)

def calculate_uav_bs_energy(data_kb, task=None):
    """
    UAV_BS is a direct radio link to a *moving* aerial node, so (unlike
    MEC/Metro/Cloud) it can't use the static nearest-MEC distance proxy --
    it needs the device's live distance to the nearest UAV_BS, which
    core/simulator.py computes fresh every round onto task.distance_to_uav_bs.
    """
    d_wireless = float(getattr(task, "distance_to_uav_bs",
                        SERVER_CONFIG.get("UAV_BS", {}).get("distance", 1500.0)) or 0.0)
    return calculate_energy_consumption(data_kb, 0.0000020, d_wireless, 0.000000001)


def calculate_backbone_energy(data_kb, layer_name, task=None):
    """
    Infrastructure transport energy proxy — NOT device energy.
    Cloud: BS/WP → Cloud wired backbone hop (grid-powered, rate 0.0 base).
    UAV_BS: its own mmWave backhaul to the core network -- unlike MEC/Metro/
    Cloud (grid power), this debits the UAV_BS's OWN battery (see
    comparison_runner.py's consume_battery() call), so it needs a nonzero
    value. Uses the same nearest-MEC-to-Cloud ground distance as a proxy
    for the backhaul distance (the UAV's exact live position isn't
    threaded into this function's signature) with a distinct per-kb base
    rate reflecting mmWave's shorter-range, lower-power link.
    Returns 0 for MEC/Metro (grid-powered, no battery to debit).
    """
    base = extract_base_layer(layer_name)
    if base not in ("Cloud", "UAV_BS"):
        return 0.0
    # BS/WP = nearest MEC to the device
    dx, dy = _device_xy(task)
    bx, by = _nearest_mec_xy_for_device(dx, dy)
    # Cloud XY from positions[]
    positions = SERVER_CONFIG.get("Cloud", {}).get("positions", [[40000.0, 40000.0]])
    cx, cy = map(float, positions[0])
    d_backbone = _euclid(bx, by, cx, cy)
    if base == "UAV_BS":
        return calculate_energy_consumption(data_kb, 0.0000010, d_backbone, 1e-9)
    return calculate_energy_consumption(data_kb, 0.0, d_backbone, 1e-9)


def calculate_device_tx_energy(data_kb, tx_power_w, tx_delay_ms):
    return round(
        _energy_from_power_duration_j(
            power_w=float(tx_power_w or 0.0),
            duration_s=_legacy_duration_ms_to_s(tx_delay_ms),
        ),
        8,
    )


def calculate_device_rx_energy(data_kb, rx_power_w, rx_delay_ms=0.0):
    return round(
        _energy_from_power_duration_j(
            power_w=float(rx_power_w or 0.0),
            duration_s=_legacy_duration_ms_to_s(rx_delay_ms),
        ),
        8,
    )


def calculate_local_compute_energy(local_power_w, processing_ms):
    return round(
        _energy_from_power_duration_j(
            power_w=float(local_power_w or 0.0),
            duration_s=_legacy_duration_ms_to_s(processing_ms),
        ),
        8,
    )


def calculate_infra_compute_energy(data_kb, layer_name, task=None):
    base = extract_base_layer(layer_name)
    if base == "MEC":
        return calculate_MEC_energy(data_kb, task)
    if base == "Metro":
        return calculate_Metro_energy(data_kb, task)
    if base == "Cloud":
        return calculate_cloud_energy(data_kb, task)
    if base == "UAV_BS":
        return calculate_uav_bs_energy(data_kb, task)
    return 0.0



# ------------------------------------------------------------------
# Other Metrics
# ------------------------------------------------------------------

def calculate_response_time(latency, processing_time):
    """Response time (ms) = latency + processing_time"""
    total_s = _sum_delay_components_s(
        _legacy_duration_ms_to_s(latency),
        _legacy_duration_ms_to_s(processing_time),
    )
    return round(_duration_s_to_legacy_ms(total_s), 2)

def calculate_bandwidth_utilization(used_bandwidth_kb, total_bandwidth_kb):
    """Utilization (%) = used/total * 100"""
    total = float(total_bandwidth_kb)
    if total <= 0.0:
        return 0.0
    return round((float(used_bandwidth_kb) / total) * 100.0, 2)

def calculate_task_failure_rate(total_tasks, failed_tasks):
    """Failure rate (%) over a period."""
    total = int(total_tasks)
    if total == 0:
        return 0.0
    return round((int(failed_tasks) / total) * 100.0, 2)

# ------------------------------------------------------------------
# Resource Utilization
# ------------------------------------------------------------------

def calculate_cpu_utilization(available_cpu, total_cpu):
    """CPU utilization (%) from available vs total."""
    total = float(total_cpu)
    if total <= 0:
        return 0.0
    return round(100.0 * (1.0 - float(available_cpu) / total), 2)

def calculate_memory_utilization(available_memory, total_memory):
    """Memory utilization (%)."""
    total = float(total_memory)
    if total <= 0:
        return 0.0
    return round(100.0 * (1.0 - float(available_memory) / total), 2)

def calculate_storage_utilization(available_storage, total_storage):
    """Storage utilization (%)."""
    total = float(total_storage)
    if total <= 0:
        return 0.0
    return round(100.0 * (1.0 - float(available_storage) / total), 2)

def calculate_congestion(total_data_kb, bandwidth_kbps):
    """Simple congestion proxy (%)."""
    bw = float(bandwidth_kbps)
    if bw <= 0:
        return 0.0
    return round((float(total_data_kb) / bw) * 100.0, 2)

# ------------------------------------------------------------------
# Mobility Metrics (aggregated by the simulator/mobility manager)
# ------------------------------------------------------------------

def calculate_handover_count(metrics):
    return getattr(metrics, "total_handovers", 0)

def calculate_handover_success_ratio(metrics):
    attempts = float(getattr(metrics, "handover_attempts", 0))
    if attempts == 0:
        return 0.0
    return float(getattr(metrics, "total_handovers", 0)) / attempts

def calculate_extra_handover_delay(metrics):
    return float(getattr(metrics, "total_handover_delay_ms", 0.0))

def calculate_task_delay_increase(baseline_delays, ho_task_delays):
    """Mean(ho - base) across paired delays."""
    diffs = [float(ho) - float(base) for ho, base in zip(ho_task_delays, baseline_delays)]
    return statistics.mean(diffs) if diffs else 0.0

def calculate_avg_rss(metrics):
    """Average RSS; returns -inf if no samples."""
    samples = getattr(metrics, "rss_samples", [])
    return sum(samples) / len(samples) if samples else -math.inf

def calculate_coverage_outage_time(metrics):
    return float(getattr(metrics, "total_outage_time_ms", 0.0))

def calculate_task_drop_rate(metrics):
    total = int(getattr(metrics, "total_tasks", 0))
    if total == 0:
        return 0.0
    dropped = int(getattr(metrics, "dropped_tasks", 0))
    return dropped / total

def calculate_throughput_variation(metrics):
    ths = getattr(metrics, "throughputs", [])
    if not ths:
        return 0.0
    return max(ths) - min(ths)

# ------------------------------------------------------------------
# Radio Channel Model (log-distance path loss + shadowing + fading)
#   RSSI(d) = tx_power - PL0 - 10*n*log10(d/d0) - 20*log10(f/f_ref) + shadowing + fading
# Same formulation used by DriveNetSim (Rappaport log-distance path-loss
# model), so both simulators produce directly comparable RF numbers.
# ------------------------------------------------------------------

def _linear_from_dbm(value_dbm):
    return _dbm_to_mw(float(value_dbm))

def _dbm_from_linear(value_mw):
    return _mw_to_dbm(max(float(value_mw), 1e-12))

def _rssi_large_scale_dbm(distance_m, path_loss_exponent=None):
    """
    Large-scale RSSI (dBm): no shadowing/fading. Stable — used for handover
    decisions so the policy isn't chasing fast-fading noise.

    path_loss_exponent overrides SIGNAL["path_loss_exponent"] -- pass
    SIGNAL["air_ground_path_loss_exponent"] for any link where either end
    (task-generating UAV or UAV-BS) is airborne: those links are far more
    line-of-sight-dominated than ground-level multipath, so they use a
    lower (closer to free-space, n~2) exponent than the ground default.
    """
    n = float(path_loss_exponent) if path_loss_exponent is not None else float(SIGNAL["path_loss_exponent"])
    pl0 = float(SIGNAL["reference_loss_db"])
    d0 = max(float(SIGNAL["reference_distance"]), 1e-6)
    tx = float(SIGNAL["tx_power_dbm"])
    freq_ghz = float(SIGNAL.get("frequency_ghz", 1.0))
    ref_freq_ghz = max(float(SIGNAL.get("reference_frequency_ghz", 1.0)), 1e-9)
    path_loss_db = _log_distance_path_loss_db(
        distance_m=float(distance_m),
        reference_distance_m=d0,
        reference_loss_db=pl0,
        path_loss_exponent=n,
        carrier_frequency_hz=max(freq_ghz, 1e-9) * 1e9,
        reference_frequency_hz=ref_freq_ghz * 1e9,
    )
    return _received_power_dbm(
        tx_power_w=10.0 ** ((tx - 30.0) / 10.0),
        antenna_gain_dbi=0.0,
        path_loss_db=path_loss_db,
    )

def _shadowing_db():
    """Log-normal shadow fading component (dB)."""
    std_db = float(SIGNAL.get("shadowing_std_db", 0.0) or 0.0)
    return _sample_shadowing_db(standard_deviation_db=std_db, rng=random)

def _fading_db():
    """Small-scale fading component (dB): Rayleigh / Rician / Nakagami / none."""
    model = str(SIGNAL.get("fading_model", "none")).lower()
    return _sample_small_scale_fading_db(model=model, rng=random)

def calculate_rssi_dbm(distance_m, include_fading=False, path_loss_exponent=None):
    """
    RSSI (dBm) at a given distance.
      include_fading=False -> large-scale only (use for HO decisions / stability)
      include_fading=True  -> + shadowing + small-scale fading (use for reported KPIs)
    """
    rssi = _rssi_large_scale_dbm(distance_m, path_loss_exponent=path_loss_exponent)
    if include_fading:
        rssi += _shadowing_db() + _fading_db()
    return rssi


def air_ground_path_loss_exponent():
    """Path-loss exponent for any link where either endpoint is airborne
    (task-generating UAV or UAV-BS) -- more line-of-sight-dominated than
    ground-level multipath, so lower (closer to free-space) than the
    ground default."""
    return float(SIGNAL.get("air_ground_path_loss_exponent", 2.2))

def max_coverage_radius_m():
    """
    Distance (m) at which large-scale RSSI drops to the receiver sensitivity
    threshold. Beyond this, a device is physically out of coverage.
    """
    n = float(SIGNAL["path_loss_exponent"])
    pl0 = float(SIGNAL["reference_loss_db"])
    d0 = max(float(SIGNAL["reference_distance"]), 1e-6)
    tx = float(SIGNAL["tx_power_dbm"])
    sens = float(SIGNAL.get("rx_sensitivity_dbm", -100.0))
    return _coverage_radius_m(
        tx_power_dbm=tx,
        receiver_sensitivity_dbm=sens,
        reference_loss_db=pl0,
        reference_distance_m=d0,
        path_loss_exponent=max(n, 1e-6),
    )

def calculate_noise_power_dbm():
    """Thermal noise power (dBm) = -174 dBm/Hz + 10log10(BW_Hz) + noise figure."""
    noise_density = float(SIGNAL.get("noise_power_dbm_per_hz", -174.0))
    bandwidth_hz = float(SIGNAL.get("bandwidth_mhz", 20.0)) * 1e6
    noise_figure_db = float(SIGNAL.get("noise_figure_db", 0.0) or 0.0)
    return _thermal_noise_power_dbm(
        allocated_bandwidth_hz=max(bandwidth_hz, 1.0),
        noise_figure_db=noise_figure_db,
        noise_density_dbm_per_hz=noise_density,
    )

def calculate_interference_power_dbm(pos_xy, serving_server, candidate_servers):
    """
    Approximate co-channel interference (dBm) at pos_xy.

    When INTERFERENCE_CONFIG["enabled"] = False (market-realistic):
      Returns -200.0 dBm (effectively zero interference), modeling modern
      interference management (frequency reuse, beamforming, scheduling).

    When INTERFERENCE_CONFIG["enabled"] = True (research/worst-case):
      Sums received power from every non-serving MEC in candidate_servers
      (simplified co-channel reuse-1 assumption, consistent with DriveNetSim).
    """
    # Check if interference modeling is enabled
    interference_enabled = bool(cfg.INTERFERENCE_CONFIG.get("enabled", False))
    if not interference_enabled:
        # Market-realistic: no interference accumulation (modern interference management)
        return -200.0

    # Research/worst-case: accumulate interference from all non-serving MECs
    x, y = float(pos_xy[0]), float(pos_xy[1])
    interferer_powers_dbm = []
    serving_name = str(getattr(serving_server, "name", "") or "")
    for srv in candidate_servers:
        if str(getattr(srv, "name", "")) == serving_name:
            continue
        d = _euclid(x, y, float(getattr(srv, "x", 0.0)), float(getattr(srv, "y", 0.0)))
        interferer_powers_dbm.append(_rssi_large_scale_dbm(d))
    combined_dbm = _aggregate_interference_power_dbm(tuple(interferer_powers_dbm))
    if combined_dbm is None:
        return -200.0
    return combined_dbm

def calculate_snr_db(rssi_dbm, noise_dbm=None):
    """Signal-to-Noise Ratio (dB)."""
    noise_dbm = calculate_noise_power_dbm() if noise_dbm is None else float(noise_dbm)
    return _signal_to_noise_ratio_db(
        received_power_dbm_value=float(rssi_dbm), noise_power_dbm=noise_dbm
    )

def calculate_sinr_db(rssi_dbm, interference_dbm, noise_dbm=None):
    """Signal-to-Interference-plus-Noise Ratio (dB)."""
    noise_dbm = calculate_noise_power_dbm() if noise_dbm is None else float(noise_dbm)
    return _signal_to_interference_noise_ratio_db(
        received_power_dbm_value=float(rssi_dbm),
        noise_power_dbm=noise_dbm,
        interference_power_dbm=float(interference_dbm),
    )

def select_best_server_by_rssi(pos_xy, candidate_servers):
    """
    Oracle helper: returns (best_server, best_rssi_dbm) among candidate_servers
    by large-scale RSSI. Used to compute regret metrics (chosen vs. oracle BS).
    """
    x, y = float(pos_xy[0]), float(pos_xy[1])
    best_server, best_rssi = None, -1e9
    for srv in candidate_servers:
        d = _euclid(x, y, float(getattr(srv, "x", 0.0)), float(getattr(srv, "y", 0.0)))
        rssi = _rssi_large_scale_dbm(d)
        if rssi > best_rssi:
            best_rssi, best_server = rssi, srv
    return best_server, best_rssi

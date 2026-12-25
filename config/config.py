from config.devices_config import DEVICE_PROFILES, DEVICE_TYPE_PROFILES


# =====================================================================
# §1  RUN / EXPERIMENT CONTROL  — the knobs you change most, all in one place
# =====================================================================
# Single home for run control. applications/MainApplication.py READS these and
# defines none of them itself. Change a run here, not in the launcher.
RANDOM_SEED = 42                 # master seed (single authority for every run)
RUN_TRAINING = True            # True = train, False = evaluate
COMPARISON_ENABLED = True        # run all RUN_MODELS (False = only MAIN_SCHEDULER)
RUN_MODELS = ["random","q_learning","dqn","double_dqn","ppo","a2c"]      # e.g. ["random","q_learning","dqn","double_dqn","ppo","a2c"]
MAIN_SCHEDULER = "dqn"           # used only when COMPARISON_ENABLED is False
OUTPUT_DIR = "output"
ACTIVE_DEVICES_ONLY = True       # update mobility only for round-active devices

# GUI
TRAINING_GUI = True
EVALUATION_GUI = True

# Multi-seed statistical campaign (Task 57)
MULTISEED = True                 # False = single-seed run (RANDOM_SEED, GUI ok)
MULTISEED_COUNT = 1             # seeds per campaign (compute-budget cap)
MULTISEED_PARALLEL = False       # serial: avoids Google-Drive sync races on concurrent CSV writes
MULTISEED_MAX_WORKERS = None     # None -> min(cpu_count, number of jobs)
EVAL_PLAN_NAME = "default"       # EvaluationPlan providing the methodology metadata

# Per-run workload sizing (merged onto the §2 profile). Set an int to override
# the profile default; leave None / {} to use the profile as-is.
ROUNDS = 500                     # capped for a tractable run (was 500; heavy at scale)
MAX_DEVICES = 50                # smaller device sweep (was 500; cost ~= devices x BSs)
WORKLOAD_OVERRIDES = {}          # any other workload keys, e.g. {"increment": 5}

# Controlled sweeps: hold one at a fixed value and vary the other. None keeps the
# normal ramp, in which device count and payload grow together.
FIXED_DEVICE_COUNT = None        # e.g. 50 -> 50 devices in every round
FIXED_PAYLOAD_KB = None          # e.g. 100 -> every task uploads 100 KB in every round

# Optional physical effects. Both are OFF by default, which keeps earlier results.
# True: a device in a coverage outage cannot use the radio, so only on-device
# execution stays available; a task with no usable action fails as an outage.
OUTAGE_ACTION_MASK_ENABLED = False
# True: every compute server serves tasks first-come, first-served. Waiting
# replaces the bounded congestion multiplier, and backlog carries between rounds.
SERVER_QUEUE_ENABLED = False
# Parallel workers per server. Workers share the server's configured compute
# rate equally, so changing this number does not add compute capacity.
SERVER_QUEUE_WORKERS = {"MEC": 1, "UAV_BS": 1, "Metro": 1, "Cloud": 1}


# INFRASTRUCTURE
# --------------
# TIER SIZING REFERENCES (keep for documentation)
# -----------------------------------------------
# Capacities are simulator units, not physical cores/GB; what is calibrated
# against real deployments is the RATIO between tiers (Onboard ~1x, UAV_BS
# ~4x, MEC ~93x, Metro ~2,100x, Cloud ~7,500x) and the latency/bandwidth/
# cost ordering. Sources used to set these ratios:
#
# [R1] Intel/SKT, "5G MEC Reference Architecture" white paper -- MEC sites
#      built from dual Xeon Scalable servers (e.g. Xeon Gold 6252N, 24C).
#      https://www.intel.com/content/dam/www/public/us/en/documents/white-papers/case-study-of-scaled-up-skt-5g-mec-reference-architecture.pdf
# [R2] Intel Network Builders / Lenovo ThinkEdge SE450 -- far-edge server
#      designs deployed at cell sites for 5G RAN + MEC.
#      https://builders.intel.com/solutionslibrary/new-lenovo-edge-server-designs-enable-5g-ran-and-mec-applications
# [R3] AWS Wavelength FAQ -- carrier MEC lives at network aggregation
#      ("Service Access Point") facilities, 10s of racks per site.
#      https://aws.amazon.com/wavelength/faqs/
# [R4] Ceragon, "What is 5G Wireless Backhaul" -- 10 Gbps+ fiber/wireless
#      backhaul per 5G site (MEC bandwidth baseline).
#      https://www.ceragon.com/what-is-5g-wireless-backhaul
# [R5] AT&T Flying COW (Cell on Wings) -- production aerial BS: tethered
#      55 lb drone, ~450 ft altitude, radios only (no server payload).
#      https://www.commercialuavnews.com/public-safety/at-t-s-flying-cow-transmits-5g-network-by-tethered-drone
#      https://www.telecomsinfrastructure.com/2023/02/evolution-of-at-flying-cow-cell-on-wings.html
# [R6] Krishnan et al., "Roofline Model for UAVs" (arXiv:2111.03792) --
#      UAV onboard compute is Jetson-class (TX2/Orin: 6-12 ARM cores,
#      8-64 GB RAM, 30-60 W) due to ~2.3 kg payload budgets.
#      https://arxiv.org/pdf/2111.03792
# [R7] Moon et al., "Implementation of mmWave long-range backhaul for
#      UAV-BS", ETRI Journal 2023 -- UAV backhaul ~1.3 Gbps peak,
#      ~300 Mbps at 10 km (UAV_BS bandwidth basis).
#      https://onlinelibrary.wiley.com/doi/full/10.4218/etrij.2023-0112
# [R8] STL Partners, "Edge Data Centres" -- metro/regional edge facilities
#      run 100-500 kW (~10-50 racks); ~10-100x a single MEC site.
#      https://stlpartners.com/articles/edge-computing/edge-data-centres/
# [R9] DCD / datacenternews -- hyperscale cloud defined as >=5,000 servers
#      and >=40 MW (often 10,000s of servers, 100+ MW): >=1,000x a MEC
#      site in compute, Tbps-class backbone, 50-150 ms user RTT.
#      https://datacenternews.org/hyperscale-vs-colocation-vs-edge/
#      https://www.datacenterdynamics.com/en/analysis/what-is-a-hyperscale-data-center/
# [R10] Cost direction: hyperscale compute is cheaper per unit than edge
#      (economies of scale), while WAN egress/backhaul transport is the
#      expensive leg -- hence Cloud has the LOWEST compute cost but the
#      HIGHEST tx_cost, and MEC the reverse. See [R3], [R9].
SERVER_CONFIG = {
    # Universal on-device compute ("Onboard") -- one per task-generating
    # device. Replaces the former per-device local_compute capacities in
    # config/devices_config.py: workload/generator.py and
    # mobility/mobile_entity.py now copy these values onto every device and
    # task (the LOCAL_DEVICE action). num_datacenters stays 0 because this
    # tier is never instantiated as a standalone Server object.
    # Sized as a smartphone / vehicle-OBU / Jetson-class embedded SoC:
    # ~1% of a ground MEC site [R6].
    "Onboard": {
        "cpu": 3_000,
        "memory": 2_048,
        "storage": 4_000,
        "bandwidth": 0,      # executes in place -- no network hop
        "latency": 0,
        "cost": 0.0,         # own hardware; energy accounted via device battery
        "tx_cost": 0.0,
        "distance": 0,
        "power_w": 3.0,      # active compute power draw, embedded SoC class [R6]
    },
    "MEC": {
        "num_datacenters": 2,
        "cpu": 280_000,      # 10s of racks of dual-Xeon servers per site [R1][R2][R3]
        "memory": 3000_00,
        "storage": 8_000_00,
        "bandwidth": 1_600_000,  # 10 Gbps-class fiber backhaul per site [R4]
        "latency": 5,
        "cost": 0.00005,
        "tx_cost": 0.00002,  # local hop is the cheap transport leg [R10]
        "distance": 1_000,
        # No hardcoded positions: base stations are placed at runtime by
        # core/simulator.py via mobility.road_network.distribute_grid_positions(),
        # which spreads num_datacenters instances evenly (equal spacing) across
        # the full CITY_AREA instead of hand-picked coordinates that don't
        # adapt when the count changes.
    },
    # Aerial edge tier (HAC -- high-altitude computing): mobile UAV base
    # stations. Real deployed aerial BS carry radios only [R5]; research
    # platforms that do carry compute carry a Jetson-class payload [R6], so
    # this tier is sized as a heavy-lift UAV with a multi-Orin payload:
    # ~4x the universal Onboard device, ~4% of a ground MEC site. Its value
    # to the scheduler is coverage and proximity (low-latency LoS radio),
    # NOT capacity. Backhaul is wireless mmWave (~0.3-1.3 Gbps [R7]), an
    # order of magnitude below MEC's fiber. Each flies a road-following
    # rectangular patrol loop (see mobility/uav_bs_patrol.py via
    # core/simulator.py._initialize_servers()). num_datacenters is the one
    # knob to scale aerial capacity up/down (set to 0 to disable the tier).
    "UAV_BS": {
        "num_datacenters": 4,
        "cpu": 12_000,       # heavy-lift multi-Orin payload, ~4% of MEC [R5][R6]
        "memory": 8_000,     # 8-64 GB class vs MEC's TB class [R6]
        "storage": 8_000,    # <=1 TB NVMe class [R6]
        "bandwidth": 12_000, # mmWave wireless backhaul, ~1/10 of MEC fiber [R7]
        "latency": 8,
        "cost": 0.00006,
        "tx_cost": 0.00002,
        "distance": 1500,
        # Noticeably higher than task-generating UAVs (drone profile,
        # 50-150m) -- these are the "high-altitude computational power" tier.
        "altitude_range_m": (220.0, 380.0),
        # Battery drains for propulsion (continuous, every round) plus
        # per-task compute/backhaul communication energy. hover_power_w is a
        # heavy-lift multi-Orin-payload estimate [R5][R6]; at 350,000J this
        # gives ~108 rounds (~9 min real flight time) of pure-hover
        # endurance -- compute/backhaul are negligible on top of that
        # (sub-Joule per task vs 3,250J/round from hover alone).
        "battery_capacity_j": 350_000.0,
        "battery_initial_j": 350_000.0,
        "battery_backed": True,
        "hover_power_w": 650.0,
        "patrol_speed_m_s": 14.0,  # slow, steady patrol along its half-city loop
    },
    "Metro": {
        "num_datacenters": 0,     # tier is a live action; matches the 2 positions below [R8]
        "cpu": 6_400_000,         # ~23x a MEC site: 100-500 kW metro edge DC [R8]
        "memory": 10_240_000,
        "storage": 40_000_000,
        "bandwidth": 16_000_000,  # ~100 Gbps metro aggregation [R4][R8]
        "latency": 50,
        "cost": 0.0001,
        "tx_cost": 0.00003,       # metro backhaul transport costs more than the local hop [R10]
        "distance": 10_000,
        "positions": [
            [2700.0, 5000.0],   # Metro_1  West aggregation layer
            [7300.0, 5000.0],   # Metro_2  East aggregation layer
        ],
    },
    "Cloud": {
        "num_datacenters": 1,
        # Deliberately NOT sized as literal hyperscale (>=1,000x MEC, [R9])
        # -- at that scale Cloud's utilization never rises above a rounding
        # error under this sim's device counts/workload, making it a
        # permanently-idle tier the scheduler can never meaningfully
        # congest. Instead sized as a large regional/enterprise datacenter,
        # ~80x a MEC site -- same reference class as Metro's ~10-100x MEC
        # [R8], just at the top of that band so Cloud stays clearly the
        # largest tier while remaining reachable under real load.
        "cpu": 22_400_000,        # ~80x a MEC site [R8]
        "memory": 24_000_000,     # ~80x a MEC site [R8]
        "storage": 64_000_000,    # ~80x a MEC site [R8]
        "bandwidth": 128_000_000, # ~80x a MEC site, still multi-hundred-Gbps-class backbone [R8]
        "latency": 100,           # real distant-cloud user RTT is 50-150 ms [R9]
        "cost": 0.00002,          # cheapest compute per unit: economies of scale [R10]
        "tx_cost": 0.00004,       # most expensive transport: WAN egress [R10]
        "distance": 1_000_000,
        "positions": [
            [1_000_000.0, 1_000_000.0],   # Cloud_1
        ],
    },
}


# Operational cost model
# ----------------------
# Monetary compute/transport rates above capture service pricing. The values
# below add realistic operation overhead from electricity, cooling, and UAV
# flight power without duplicating per-tier cost constants.
#
# References:
# - EIA Electric Power Monthly, Table 5.6.A: US commercial electricity prices
#   are on the order of 0.13 USD/kWh => ~3.6e-8 USD/J.
# - The Green Grid PUE definition: total facility energy / IT equipment energy.
# - Uptime Institute / hyperscale efficiency reports: modern large facilities
#   are near ~1.1-1.2 PUE, while smaller edge sites are less efficient.
OPERATIONAL_COST = {
    "electricity_cost_per_j": 3.6e-8,
    "onboard_compute_cost": 0.00001,
    "onboard_comm_cost": 0.000002,
    "pue_by_tier": {
        "LOCAL_DEVICE": 1.00,
        "MEC": 1.35,
        "UAV_BS": 1.10,
        "METRO": 1.45,
        "CLOUD": 1.20,
    },
}

# Device-side waiting/active-idle power used to debit the task-generating
# device while it waits for a task response. This is battery energy paid by
# the originating device, not by MEC/UAV_BS/Cloud infrastructure.
DEVICE_WAIT_POWER_W = {
    "environment_sensor": 0.05,
    "smart_meter": 0.05,
    "smart_parking_sensor": 0.05,
    "street_light_controller": 0.20,
    "public_safety_wearable": 0.20,
    "smart_camera": 1.20,
    "city_gateway": 1.50,
    "traffic_controller": 1.00,
    "connected_car": 2.00,
    "emergency_vehicle": 2.00,
    "drone": 2.00,
    "public_transport_bus": 2.00,
    "default": 1.00,
}

# WORKLOAD
# --------
# cpu_per_kb is calibrated against SERVER_CONFIG["Onboard"]: a typical task
# (500 KB x 4 = 2,000 CPU units) fits on the universal on-device tier
# (3,000) with headroom, occupies ~1/6 of a UAV_BS (12,000) and ~0.7% of a
# MEC site (280,000) -- matching the real-world rule that a device can run
# its own workload, an aerial node serves a handful of tasks, and a MEC
# site serves a neighborhood [R1][R6]. The old value (80) predates the
# realistic tier recalibration and would make every task larger than the
# whole Onboard/UAV_BS tiers.
# Shared device/workload knobs -- the single place to edit device scaling
# (start_devices, max_devices, increment) and per-task sizing for BOTH run
# modes. Omit "rounds" (set it to None) to auto-derive a pure ramp of
# (max_devices - start_devices) / increment + 1 rounds with no plateau.
#
# Per-device data size ramps the same way as device count: it starts at
# start_data_per_device_kb, grows by data_increment_kb every round, and
# holds at max_data_per_device_kb once reached (see
# WorkloadGenerator.generate_tasks() in workload/generator.py). Set both
# start/max to the same value (or data_increment_kb to 0) to keep it flat.
BASE_WORKLOAD = {
    "start_devices": 1,
    "max_devices": 500,
    "increment": 1,
    "start_data_per_device_kb": 1,
    "max_data_per_device_kb": 400,
    "data_increment_kb": 1,
    "data_per_device_kb": 400,  # fallback for any code reading this key directly
    "cpu_per_kb": 4,
    "memory_per_kb": 0.2,
    "rounds": 500,
    "profile": "default",
}

# Priority-class specific workload profiles
# URLLC: 80 KB (emergency/safety apps with small payloads)
# mMTC: 400 KB (sensor networks, regular data collection)
# eMBB: 400 KB (high-bandwidth, media/download applications)
URLLC_WORKLOAD = {
    "start_devices": 1,
    "max_devices": 500,
    "increment": 1,
    "start_data_per_device_kb": 0.2,
    "max_data_per_device_kb": 80,
    "data_increment_kb": 0.16,
    "data_per_device_kb": 80,
    "cpu_per_kb": 4,
    "memory_per_kb": 0.2,
    "rounds": 200,
    "profile": "urllc",
}

mMTC_WORKLOAD = dict(BASE_WORKLOAD)
mMTC_WORKLOAD["profile"] = "mmtc"

eMBB_WORKLOAD = dict(BASE_WORKLOAD)
eMBB_WORKLOAD["profile"] = "embb"

# Mapping from priority class to workload profile
# Priority 1 = URLLC, Priority 2 = mMTC, Priority 3 = eMBB
PRIORITY_WORKLOADS = {
    1: URLLC_WORKLOAD,
    2: mMTC_WORKLOAD,
    3: eMBB_WORKLOAD,
}

# Evaluation uses the base as-is.
EVAL_WORKLOAD = dict(BASE_WORKLOAD)

# DriveNetSim separates training length from evaluation scale. SmartCity uses
# the same idea: training keeps heterogeneous devices, but does not train every
# model on the full 10..2000 evaluation sweep. Training inherits the base;
# override only what should differ, e.g.:
#   TRAIN_WORKLOAD = {**BASE_WORKLOAD, "max_devices": 150, "rounds": 400}
TRAIN_WORKLOAD = dict(BASE_WORKLOAD)

# Active workload. MainApplication refreshes this for train/evaluation runs
# via apply_workload_profile(); mutated in place so every module that imported
# the dict object sees the active values.
WORKLOAD = dict(EVAL_WORKLOAD)

# RL MODEL SETTINGS
# -----------------
# 22 task-level features + 6 tiers x 10 per-tier features = 82. Bumping either
# ACTION_DIM or the per-tier feature count in common_state.py requires
# updating STATE_DIM to match, or features silently get truncated.
STATE_DIM = 82
ACTION_DIM = 6
LEARNING_RATE = 0.001
# Tabular Q-learning updates one table cell at a time, so the neural-network
# rate above would need thousands of visits per cell. 0.1 is the usual tabular value.
QLEARNING_LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
MEMORY_SIZE = 10000
BATCH_SIZE = 32
# Gradient steps are expensive relative to simply recording a transition
# (forward+backward+optimizer.step dominate wall-clock at high device counts).
# Every transition is still stored every call; only the actual weight update
# is throttled to once per this many calls, matching the update_frequency=4
# convention from the original Nature DQN paper.
LEARN_EVERY_N_DECISIONS = 4
# Double DQN only (scheduler/models/double_dqn_policy.py) -- how many
# learn()-triggered gradient steps elapse between hard-copying the online
# network's weights into the target network. Plain DQN (dqn_policy.py) is
# untouched and has no target network at all; this exists solely so the two
# can be compared as separate, selectable models under identical conditions.
TARGET_NETWORK_SYNC_EVERY = 250
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
EPSILON_DECAY_GRANULARITY = "round"
# Import-time default only -- apply_workload_profile() recomputes this from
# the active training schedule (including any overrides) at run start.
EPSILON_DECAY_STEPS = int(TRAIN_WORKLOAD.get("rounds", 200) or 200)
PPO_CLIP = 0.2
PPO_EPOCHS = 4
A2C_VALUE_WEIGHT = 0.5
ENTROPY_WEIGHT = 0.01
# L2 pull on raw policy logits -- bounds their magnitude and prevents the
# late-training policy collapse PPO otherwise shows on harder state->action
# mappings. Validated by a bandit sweep AFTER the one-step-return /
# advantage-only-normalization fixes: 1e-3 learns stably to ~96% optimal with
# no collapse (1e-5 diverged; 1e-2 with entropy 0.02 was marginally tighter).
PPO_LOGIT_L2 = 1e-3

# SCHEDULING RULES
# ----------------
LOCAL_DEVICE_ENABLED = True
PRIORITY_SPILLOVER_ENABLED = True
# "priority_dam" ignores the scheduler's selected_action entirely and always
# routes through the fixed policy_order -- that's appropriate ONLY for the
# rule_based baseline, not for a genuine learner. "selected_then_policy" (see
# scheduler_helper/spillover.py::build_route) tries the model's actual choice
# first and only falls through the remaining policy_order tiers if that
# specific one can't actually be allocated -- i.e. the overflow/spillover-to-
# next-tier safety net still works, it just no longer overrides a decision
# that would have succeeded on its own.
PRIORITY_SPILLOVER_MODE = "selected_then_policy"

# Battery-aware and service-class-aware scheduling thresholds.
BATTERY_MIN_LOCAL_EXEC_RATIO = 0.20
BATTERY_LOW_RATIO = 0.30
URLLC_LOCAL_MIN_BATTERY_RATIO = 0.25
UAV_BS_MIN_BATTERY_RATIO = 0.25
# Once a UAV_BS's battery crosses UAV_BS_MIN_BATTERY_RATIO it's masked out
# (grounded) for this many rounds -- representing a return-to-base
# swap/recharge cycle -- then reset to full charge and back in rotation.
# 20 rounds = 100s simulated, a plausible ground-crew battery-swap turnaround
# (much shorter than the ~81-round flight endurance itself). Without this,
# a UAV_BS that drains once never becomes available again for the rest of
# the run.
UAV_BS_RECHARGE_ROUNDS = 20
MMTC_MEC_RESERVATION_UTIL = 70.0
EMBB_EDGE_UTIL_THRESHOLD = 50.0


DQN_STRICT_MASK_TRAIN = False
DQN_STRICT_MASK_EVAL = True
RL_MIN_TARGET_VALID_ACTIONS = 2
RL_ENABLE_STRICT_PRIORITY_GATE = True

# PRIORITY CLASSES
# ----------------
# OBJECTIVE (what the scheduler should LEARN to do, not a hard rule to
# execute):
#   - URLLC (priority 1): minimize delay above all else.
#   - mMTC  (priority 2): minimize energy / battery use above all else.
#   - eMBB  (priority 3): prefer higher-capacity tiers (MEC/UAV_BS, then
#           Cloud) when they have headroom, since eMBB needs bandwidth and
#           tolerates the loosest deadline of the three.
#
# tier_order/tier_thresholds below exist to SHAPE the reward (via
# objective_weights, class_policy_bonus, embb_compute_fit, etc. in
# scheduler/common/common_reward.py) so the agent is nudged toward this
# behavior and learns it through training -- they are guidance, not an
# if/then decision tree that should pick the action for the agent. If a
# mask collapses to a single legal action derived from this tier order
# (see scheduler/common/common_state.py::_priority_rule_mask), the
# learned policy has nothing left to decide and every scheduler
# (trained or not) is forced through the same fixed choice -- that
# defeats the point of training/comparing RL models in the first place.
# Per-class objective emphasis. The reward uses the CONTINUOUS delay signal
# (delay_score = how far realized delay sits under the class deadline); the
# BINARY SLA-violation flag carries ~zero weight in the reward (diagnostic only).
# So "high delay weight" rewards genuinely-low latency without over-penalizing an
# individual missed deadline. Emphasis per class: URLLC -> delay (latency is its
# defining requirement), mMTC -> device battery, eMBB -> compute/throughput.
# Generation-specific deadlines are resolved by config.scenarios at task creation.
PRIORITY_PROFILES = {
    1: {
        "name": "URLLC",
        "deadline_ms": 300,
        "tier_order": ["LOCAL_DEVICE", "MEC", "UAV_BS", "METRO", "CLOUD"],
        "allowed_tiers": ["LOCAL_DEVICE", "MEC", "UAV_BS", "METRO", "CLOUD"],
        "tier_thresholds": {"LOCAL_DEVICE": 90.0, "MEC": 90.0, "UAV_BS": 75.0, "METRO": 90.0, "CLOUD": 100.0},
        "avoid_tiers": [],
        "deadline_weight": 5.0,
        "energy_weight": 0.5,
        "cost_weight": 0.4,
        "objective_weights": {
            "delay": 5.0,
            "device_battery": 0.5,
            "server_battery": 0.5,
            "compute": 1.0,
            "cost": 0.3,
            "mobility": 1.5,
            "policy": 0.8,
        },
    },
    2: {
        "name": "mMTC",
        "deadline_ms": 600,
        "tier_order": ["MEC", "UAV_BS", "METRO", "CLOUD", "LOCAL_DEVICE"],
        "allowed_tiers": ["MEC", "UAV_BS", "METRO", "CLOUD", "LOCAL_DEVICE"],
        "tier_thresholds": {"MEC": 70.0, "UAV_BS": 70.0, "METRO": 90.0, "CLOUD": 100.0,  "LOCAL_DEVICE": 50.0},
        "avoid_tiers": [],
        "deadline_weight": 0.1,
        "energy_weight": 4.0,
        "cost_weight": 0.8,
        "objective_weights": {
            "delay": 0.1,
            "device_battery": 4.0,
            "server_battery": 1.0,
            "compute": 0.5,
            "cost": 0.8,
            "mobility": 0.4,
            "policy": 0.8,
        },
    },
    3: {
        "name": "eMBB",
        "deadline_ms": 1000,
        "tier_order": ["MEC", "UAV_BS", "METRO", "CLOUD"],
        "allowed_tiers": ["MEC", "UAV_BS", "METRO", "CLOUD"],
        "tier_thresholds": {"MEC": 50.0, "UAV_BS": 50.0, "METRO": 90.0, "CLOUD": 100.0},
        "avoid_tiers": ["LOCAL_DEVICE"],
        "deadline_weight": 0.2,
        "energy_weight": 0.5,
        "cost_weight": 0.7,
        "objective_weights": {
            "delay": 0.2,
            "device_battery": 0.5,
            "server_battery": 0.8,
            "compute": 4.0,
            "cost": 0.7,
            "mobility": 0.8,
            "policy": 0.8,
        },
    },
}

# SIMULATION
# ----------
# High-level toggles for what to print/log each round.
SIMULATION = {
    "rounds": 1,
    # Radio-access density is independent from SERVER_CONFIG MEC compute count.
    # Keep the legacy topology as the regression/headless default.  The Live
    # Map explicitly activates the interactive profile before it starts.
    "deployment_profile": "fr1_city_coverage",
    "interactive_deployment_profile": "fr1_density_sweep_16",
    "print_cost": True,
    "print_congestion": True,
    "log_assignments": True,
    "print_metrics": False,
}

# Flush the wide per-decision offloading CSV every N rows. Larger values are
# faster during long training runs; the file is always flushed at model finish.
SMARTCITY_CSV_FLUSH_INTERVAL = 1000

# Convert task CPU demand into processing duration. DriveNet uses a
# cpu_per_kb workload scale; this factor makes utilization visible without
# making every small IoT task occupy a MEC for many seconds.
CPU_PROCESSING_TIME_SCALE_MS = 1000.0
MIN_PROCESSING_TIME_MS = 1.0
# On-device compute uses a different timing scale from shared servers. The
# server scale is intentionally large enough to expose congestion effects; using
# it for an embedded device made LOCAL_DEVICE look slower than distant tiers.
LOCAL_PROCESSING_TIME_SCALE_MS = 80.0
LOCAL_MIN_PROCESSING_TIME_MS = 1.0

# Delay used by the scheduler/reward after the July 2026 calibration request:
# propagation + handover + tier constant only. Transmission and processing stay
# reported separately, but are excluded from this objective delay.
TIER_DELAY_CONSTANT_MS = {
    "LOCAL_DEVICE": 0.2,
    "MEC": 5.0,
    "UAV_BS": 12.0,
    "METRO": 50.0,
    "CLOUD": 100.0,
}

# Continuous energy made visible per task without changing the existing
# mobility-layer battery drain. UAV_BS hover is shared across served tasks by a
# configurable divisor so the cost is visible but not charged as a full 650 W
# round to every individual task.
PROPULSION_ENERGY_AMORTIZATION_TASKS = 1.0
UAV_BS_HOVER_ENERGY_AMORTIZATION_TASKS = 25.0

# Congestion-aware delay (scheduler/common/common_servers.py::processing_time_ms):
# effective_ms = base_ms / max(1 - u_avg, CONGESTION_HEADROOM_FLOOR), where
# u_avg is this server's average utilization just before/after admitting the
# task. Smaller floor = sharper penalty near full capacity (0.05 caps the
# multiplier at 20x instead of diverging as utilization -> 100%).
CONGESTION_HEADROOM_FLOOR = 0.05


def total_rounds(workload=None):
    workload = workload or WORKLOAD
    configured_rounds = workload.get("rounds")
    if configured_rounds is not None:
        return max(1, int(configured_rounds or 1))
    start = int(workload.get("start_devices", 1) or 1)
    maximum = int(workload.get("max_devices", start) or start)
    increment = max(1, int(workload.get("increment", 1) or 1))
    return max(1, ((maximum - start) // increment) + 1)


def decisions_per_model(workload=None):
    workload = workload or WORKLOAD
    start = int(workload.get("start_devices", 1) or 1)
    maximum = int(workload.get("max_devices", start) or start)
    increment = max(1, int(workload.get("increment", 1) or 1))
    total = 0
    for round_index in range(total_rounds(workload)):
        total += min(maximum, start + round_index * increment)
    return total


def apply_workload_profile(train_mode=False, overrides=None):
    """Activate the DriveNet-style workload profile for this run.

    `overrides` (e.g. {"max_devices": 500, "increment": 5}) is merged on top
    of the selected profile so run launchers can rescale the device sweep
    without editing this module. Setting "rounds" to None auto-derives a
    pure ramp of (max_devices - start_devices) / increment + 1 rounds.
    """
    profile = TRAIN_WORKLOAD if bool(train_mode) else EVAL_WORKLOAD
    # Run overrides default to §1 (WORKLOAD_OVERRIDES + ROUNDS/MAX_DEVICES) so
    # the launcher does not carry its own copy; an explicit `overrides` still wins.
    run_overrides = dict(WORKLOAD_OVERRIDES) if overrides is None else dict(overrides)
    if overrides is None:
        if ROUNDS is not None:
            run_overrides.setdefault("rounds", ROUNDS)
        if MAX_DEVICES is not None:
            run_overrides.setdefault("max_devices", MAX_DEVICES)
        if FIXED_DEVICE_COUNT is not None:
            count = int(FIXED_DEVICE_COUNT)
            if count < 1:
                raise ValueError("FIXED_DEVICE_COUNT must be at least 1 or None")
            run_overrides.update(start_devices=count, max_devices=count)
        if FIXED_PAYLOAD_KB is not None:
            if not float(FIXED_PAYLOAD_KB) > 0.0:
                raise ValueError("FIXED_PAYLOAD_KB must be positive or None")
            run_overrides["fixed_payload_kb"] = float(FIXED_PAYLOAD_KB)
    merged = {**profile, **run_overrides}
    WORKLOAD.clear()
    WORKLOAD.update(merged)
    # Epsilon must decay over the TRAINING schedule regardless of run mode --
    # a scheduler built after this call reads the refreshed value through
    # scheduler.common.common_config's __getattr__ delegation. Without this,
    # the import-time constant would ignore any rounds/device overrides.
    train_workload = dict(TRAIN_WORKLOAD)
    if bool(train_mode):
        train_workload = merged
    globals()["EPSILON_DECAY_STEPS"] = total_rounds(train_workload)
    return WORKLOAD

# MOBILITY AND PROPAGATION
# ------------------------
CITY_AREA = {
    "xmin": 0.0, "xmax": 10000.0,
    "ymin": 0.0, "ymax": 10000.0,
}

BS_CLOUD_DISTANCE_M = 1_000_000.0
# BS (ground MEC access point) -> Metro aggregation node backbone distance --
# a real wired hop, same as the BS->Cloud one, previously only modeled for
# Cloud even though Metro is also a physically separate node
# (SERVER_CONFIG["Metro"]["positions"]).
BS_METRO_DISTANCE_M = SERVER_CONFIG.get("Metro", {}).get("distance", 10_000.0)

WIRELESS_PROP_SPEED  = 3.0e8      # ~speed of light in air
WIRED_PROP_SPEED     = 2.0e8      # ~fiber
WIRELESS_DELAY_SCALE = 1000
# 10 (not 100): with the 1,000 km BS->Cloud backbone this yields ~50 ms of
# wired path delay, so Cloud's end-to-end floor (100 ms base latency + ~50 ms
# backbone + wireless hop) lands in the measured 50-150 ms distant-cloud RTT
# range [R9] instead of the former ~800 ms.
WIRED_DELAY_SCALE    = 10
OB_PROP_DELAY_MS = 0.20


MOBILITY_CONFIG = {
    "enabled": True,
    "apply_to_servers": False,        # infra is usually fixed; flip True if you really want it mobile
    "num_entities": 50,
    # Larger step means larger per-round movement (5 s).
    "time_step_ms": 5000,
    "handover_latency_ms": 5,
    "handover_threshold_db": 3,
    # Keep entities inside the configured 10 km x 10 km city area.
    "area": CITY_AREA,
}

# RADIO CHANNEL MODEL (log-distance path loss + shadowing + fading)
# --------------------------------------------------------------
# Same formulation as DriveNetSim's SIGNAL block (Rappaport log-distance
# path-loss model), retuned for an urban smart-city MEC deployment instead
# of a roadside V2I link: higher path-loss exponent (NLoS street canyons),
# 3.5 GHz mid-band 5G, wider channel.
SIGNAL = {
    "tx_power_dbm": 23.0,             # device transmit power (dBm)
    "path_loss_exponent": 2.8,        # urban NLoS (2.0 free-space .. 3.5 dense urban)
    "air_ground_path_loss_exponent": 2.2,  # any link touching an airborne UAV/UAV_BS: more
                                            # line-of-sight-dominated than ground multipath
    "reference_distance": 1.0,        # d0 (m)
    "reference_loss_db": 30.0,        # PL(d0) (dB) — free-space @ 1 m
    "reference_frequency_ghz": 1.0,
    "frequency_ghz": 3.5,             # mid-band 5G NR
    "bandwidth_mhz": 20.0,
    "noise_power_dbm_per_hz": -174.0, # thermal noise floor at 290K
    "noise_figure_db": 7.0,           # typical IoT/handset receiver noise figure
    "shadowing_std_db": 8.0,          # log-normal shadow fading std-dev
    "fading_model": "rayleigh",       # rayleigh | rician | nakagami | none
    "interference_margin_db": 3.0,
    "rx_sensitivity_dbm": -100.0,     # below this, link is in outage
    "link_efficiency": 0.75,         # PHY/MAC overhead derating on Shannon capacity (DriveNetSim default)
}

# INTERFERENCE MODEL CONTROL
# ---------------------------
# Enable/disable co-channel interference accumulation in transmission delay calculation.
# When disabled (market-realistic): uses fixed Shannon capacity based on SINR without interference.
# When enabled (research/worst-case): accumulates interference from all non-serving MECs.
INTERFERENCE_CONFIG = {
    "enabled": False,  # Market-realistic default: no interference accumulation
    # Set to True for research/stress-test scenario: all MECs interfere
}

# HANDOVER / MOBILITY ROBUSTNESS (mirrors DriveNetSim's acmobility.py knobs)
# --------------------------------------------------------------
HANDOVER_INTERRUPTION_MS = 25.0     # radio-link interruption while HO executes
HANDOVER_FAILURE_PROB = 0.03        # probability an attempted handover fails
DWELL_TIME_ERROR_STD = 0.15         # relative std-dev of dwell-time prediction error
OUTAGE_PROBABILITY = 0.01           # transient coverage-outage probability per round
DWELL_EXPIRE_THRESHOLD_MS = 1.0     # remaining dwell below this => "dwell_expired" trigger


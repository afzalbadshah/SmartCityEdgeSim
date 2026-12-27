# SmartCityEdgeSim

**SmartCityEdgeSim** is a Python-based simulation framework for AI-driven task offloading in smart city edge computing environments. It models mobile IoT devices, ground MEC servers, UAV base stations, Metro Edge infrastructure and Cloud resources to evaluate intelligent scheduling decisions under mobility, congestion and resource constraints.

This README describes **version 1.3**, the version used in the related paper. Earlier versions are on the [releases page](https://github.com/afzalbadshah/SmartCityEdgeSim/releases).

**Contents:** [About](#about) · [Capabilities](#main-capabilities) · [How a run works](#how-a-run-works) · [Architecture](#system-architecture) · [Tiers](#execution-tiers) · [Devices and services](#devices-and-services) · [Mobility and radio](#mobility-and-radio) · [Scheduling](#scheduling) · [Installation](#installation) · [Running](#run-the-simulator) · [Settings](#main-settings) · [Output](#output-files) · [Example results](#example-results) · [Extending](#extending-the-simulator) · [Limits](#known-limits) · [Licence](#licence)

## About

SmartCityEdgeSim is a discrete-round simulator (one round is 5 seconds) of a 10 km x 10 km city. In every round the active devices move, attach to a radio access point and create a task. A scheduling policy decides where each task runs. The task is then split into packets, sent hop by hop, computed on the chosen server and written to a CSV file with its delay, energy, cost and deadline result.

It is meant for researchers who want to test an offloading idea without building a whole city first. The tiers, devices, workload, radio settings and policies are all configurable, and a new policy can be added without touching the mobility, network or reporting code. SmartCityEdgeSim does not replace a protocol-level network simulator such as ns-3 or a detailed traffic simulator such as SUMO.

## Main Capabilities

- Mobility-aware task offloading for pedestrians, vehicles, UAVs and fixed sensors
- Execution on the device, a MEC server, a UAV base station, Metro Edge or Cloud
- An extension interface for collaboration between MEC servers, switched off by default
- Seven policies (random, rule-based, Q-learning, DQN, Double DQN, PPO, A2C) and a separate actor-critic handover agent
- Three service classes: URLLC, mMTC and eMBB
- Packet-level network model with path loss, SINR, retries and shared-link queues
- Coverage outages, handover failures and battery-backed UAV base stations
- Optional waiting queues at the compute servers
- Several seeds per experiment, with a mean, range and 95% confidence interval
- Live Tkinter map, training plots and detailed CSV logs

## How a Run Works

![Flow of one simulation run: setup, rounds, tasks and final outputs](docs/figures/simulation-flow.png)

*One run, from loading the settings to writing the logs.*

1. **Setup:** the settings, the scheduling policy and the seed are loaded, and the servers and devices are created.
2. **Each round:** the active devices move, their radio link and handover are updated, finished tasks release their server resources, and every active device creates one task.
3. **Each task:** the simulator builds the state and the list of possible actions, the policy picks one, and the task is sent and computed. Its delay, energy, cost and reward are then recorded. In training runs, the policy also learns from the result.
4. **End:** training runs save the policy weights, and every run writes its logs.

Server load and device batteries carry over from one task to the next and from round to round, so an early decision can affect later tasks.

## System Architecture

```text
SmartCityEdgeSim/
├── applications/      # Main entry point
├── config/            # All settings: run, servers, workload, radio, topology, power, tariffs
├── core/              # Simulation loop, task execution, network runtime, reporting
├── docs/              # Guide to the packet execution path, figures
├── entities/          # Task, server and resource models
├── live/              # Live map and training window
├── metrics/           # Channel, delay, energy and cost formulas
├── mobility/          # Movement models and the handover agent
├── network/           # Packets, links, routing, retries and accounting
├── scheduler/         # Policies, state, reward and the comparison runner
├── tests/             # Automated tests
├── tools/             # Seed aggregation and extra plots
├── visualization/     # Plotting code
├── workload/          # Task generation
├── LICENSE
├── requirements.txt
└── README.md
```

![Packages of SmartCityEdgeSim and how they depend on each other](docs/figures/packages.png)

*The packages and their main classes. `core` runs the simulation and calls the other packages; every package reads its settings from `config`.*

![Class diagram of SmartCityEdgeSim](docs/figures/classes.png)

*The main classes. `Simulator` owns the workload, servers, mobility and task execution, and `ComparisonRunner` connects them to the chosen policy.*

<img width="1471" height="747" alt="6_end_statistics" src="https://github.com/user-attachments/assets/36756f3e-cd50-40fa-b09f-be154a033f92" />

*Example statistics window from the first release.*

## Execution Tiers

| Tier | Role | Default |
|---|---|---|
| Local device | Runs the task on the device, no upload | on |
| MEC | Nearby ground edge server | 2 servers |
| MEC collaboration | Another MEC server takes the task | off (extension interface) |
| UAV base station | Small moving edge server | 4 |
| Metro Edge | Regional server with more capacity | off (`num_datacenters` is 0) |
| Cloud | Largest and farthest tier | 1 |

MEC collaboration is part of the action space, but no task is sent to a second MEC server until you supply a rule that picks one. Add that rule for `ACTION_MEC_COLLAB` in `action_server()` in `scheduler/common/common_servers.py`, where the action currently returns no server, together with the delay and cost of the extra hop.

The default capacities below are in simulator units, not physical cores or gigabytes. What matters is the ratio between the tiers. All of them can be changed in `SERVER_CONFIG` in `config/config.py`.

| Tier | CPU | Memory | Storage | Bandwidth | Tier delay |
|---|---|---|---|---|---|
| Local device | 3,000 | 2,048 | 4,000 | no network hop | 0 ms |
| MEC | 280,000 | 300,000 | 800,000 | 1,600,000 | 5 ms |
| UAV base station | 12,000 | 8,000 | 8,000 | 12,000 | 8 ms |
| Metro Edge | 6,400,000 | 10,240,000 | 40,000,000 | 16,000,000 | 50 ms |
| Cloud | 22,400,000 | 24,000,000 | 64,000,000 | 128,000,000 | 100 ms |

## Devices and Services

There are 12 device types: traffic controllers, emergency vehicles, connected cars, buses, drones, smart cameras, environment sensors, smart meters, parking sensors, street light controllers, city gateways and public safety wearables. Each has its own workload, battery, radio energy and movement settings in `config/devices_config.py`.

Every device belongs to one of three service classes:

| Class | Typical need | Deadline | Main weight in the reward |
|---|---|---|---|
| URLLC | Fast response | 300 ms | Delay |
| mMTC | Low energy use | 600 ms | Device battery |
| eMBB | Large data and compute | 1,000 ms | Compute capacity |

## Mobility and Radio

| Moving entity | Speed | Movement |
|---|---|---|
| Pedestrian | 0.5 to 2.2 m/s | Random waypoints inside a city block |
| Vehicle | 4 to 33 m/s | Along the streets of a road grid |
| UAV device | 8 to 22 m/s | Free flight at 50 to 150 m |
| UAV base station | 14 m/s | Rectangular patrol at 220 to 380 m, with battery and recharge |

Sensors, meters, cameras and gateways stay in place. The link quality comes from a log-distance path-loss model, and a handover agent chooses the access point from signal strength, load and movement. The logs hold signal strength, SINR, handover delay and failures, and coverage outages.

A device first reaches an access point and then, if needed, the server behind it. The [packet execution guide](docs/PACKET_EXECUTION_GUIDE.md) explains this path step by step.

## Scheduling

![State, policy, action and learning steps of the scheduler](docs/figures/scheduling.png)

*Every policy uses the same state, the same list of possible actions and the same reward. Dashed tiers are used only when you configure them.*

- **State:** 82 numbers, made of 22 about the task, device and link, and 10 for each of the six possible actions.
- **Action mask:** marks the tiers that exist and can be reached for this task.
- **Reward:** a weighted score between -10 and 10. The weights depend on the service class and are set in `PRIORITY_PROFILES` in `config/config.py`.

| Policy | Name in `RUN_MODELS` | Type |
|---|---|---|
| Random | `random` | No learning; picks any possible action |
| Rule-based | `rule_based` | No learning; fixed tier order with load limits |
| Q-learning | `q_learning` | Table-based learning |
| DQN | `dqn` | Neural network, value-based |
| Double DQN | `double_dqn` | Neural network, value-based |
| PPO | `ppo` | Neural network, actor-critic |
| A2C | `a2c` | Neural network, actor-critic |

## Installation

The simulator was tested on Windows 11 with Python 3.14 and PyTorch 2.9.1 (version 1.2, which has the same simulation code), and on Linux with Python 3.13 and PyTorch 2.15 (version 1.3), both with the CPU version of PyTorch.

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The live map uses Tkinter. It comes with most Python installers; some Linux systems need the `python3-tk` package.

## Run the Simulator

All settings are at the top of `config/config.py`. **The defaults train six models for 500 rounds each, which can take about an hour or more.** For a first try, use a small run:

```python
RUN_MODELS = ["random", "dqn"]
ROUNDS = 40
MAX_DEVICES = 30
```

Then start it from the repository folder:

```bash
python -m applications.MainApplication
```

1. **Train** with `RUN_TRAINING = True`. Weights are saved in `trained_model/seed_1/`, `trained_model/seed_2/` and so on, separately for each model.
2. **Evaluate** with `RUN_TRAINING = False`, using the same seed settings. A message appears if a model has no trained weights.
3. **Combine the seeds**:

```bash
python -m tools.aggregate_seeds output/evaluation
```

Results are written to `output/exploration/` (training) and `output/evaluation/`. Each run has one `results.csv` per model. For the live map, set `MULTISEED = False`, `RUN_TRAINING = False` and `EVALUATION_GUI = True`.

## Main Settings

| Setting in `config/config.py` | Default | Meaning |
|---|---|---|
| `RANDOM_SEED` | 42 | Master seed |
| `MULTISEED_COUNT` | 1 | Number of seeds; use at least 5 for a useful confidence interval |
| `MULTISEED_PARALLEL` | False | Run the jobs in parallel |
| `ROUNDS`, `MAX_DEVICES` | 500, 50 | Length of the run and highest device count |
| `FIXED_DEVICE_COUNT` | None | Same number of devices in every round; None keeps the growing count |
| `FIXED_PAYLOAD_KB` | None | Same upload size for every task; None keeps the normal growth |
| `SERVER_CONFIG["UAV_BS"]["num_datacenters"]` | 4 | Number of UAV base stations; 0, 2 and 4 are tested |
| `OUTAGE_PROBABILITY` | 0.01 | Chance of a short coverage outage per device and round |
| `OUTAGE_ACTION_MASK_ENABLED` | False | During an outage, only on-device execution is offered |
| `SERVER_QUEUE_ENABLED` | False | Tasks wait when a server is busy |
| `SERVER_QUEUE_WORKERS` | 1 per tier | Parallel workers per server; they share its capacity equally |

At the same seed, every policy receives the same device positions, tasks and random outage draws. In long runs, small differences are still possible when a policy's own load changes which base station a device joins.

The server queue was compared with M/M/1 and M/M/c theory. The mean wait was within 4.3% of theory in the cases tested (loads of 0.5 and 0.7, with 1, 2 and 4 workers).

## Tests

```bash
python -m unittest discover -s tests
```

The suite has 311 tests and takes about one minute.

## Output Files

![Which data each part of the simulator writes and how the plots use it](docs/figures/reporting.png)

*Files written during a run (solid arrows) and read afterwards by the plotting code (dashed arrows).*

The results of each seed and policy are kept apart, for example in `output/evaluation/seed_1/offloading/dqn/`. The most useful file is `results.csv`, which has one row per task.

## Metrics Logged

- Execution tier, server and wireless access point
- Access, transmission, propagation, link-queue, server-queue and processing delay
- Deadline result and the reason for a failure
- Device, network and compute energy
- Processing and transmission cost
- CPU, memory and storage utilization, and congestion
- Signal strength, SINR, handovers and outages
- Reward and training loss

## Example Results

These figures show what the simulator can report. They come from one example setup and are **not a ranking of the policies**: many of the confidence intervals overlap, and other settings will give other results.

The example uses version 1.3 with seven policies, five seeds, 500 rounds, 1 to 50 devices and `FIXED_PAYLOAD_KB = 100`. Each learning policy was trained first and then evaluated without exploration. Shaded bands and error bars are 95% confidence intervals over the five seeds.

### Where the tasks run

| URLLC | mMTC | eMBB |
|---|---|---|
| ![Share of URLLC tasks per tier and policy](docs/figures/utilization_share_urllc.png) | ![Share of mMTC tasks per tier and policy](docs/figures/utilization_share_mmtc.png) | ![Share of eMBB tasks per tier and policy](docs/figures/utilization_share_embb.png) |

*Share of tasks sent to each tier. In this setup, every policy except Random sends a larger share of eMBB tasks to the Cloud than of the other two classes.*

![Tier shares and delay for 10 to 50 active devices](docs/figures/offloading_all_tiers_delay.png)

*The same shares and the total delay as the number of active devices grows.*

### Delay

| URLLC | mMTC | eMBB |
|---|---|---|
| ![Mean delay of URLLC tasks](docs/figures/e2e_mean_urllc.png) | ![Mean delay of mMTC tasks](docs/figures/e2e_mean_mmtc.png) | ![Mean delay of eMBB tasks](docs/figures/e2e_mean_embb.png) |

*Mean delay of completed tasks for 10 to 50 active devices.*

| URLLC | mMTC | eMBB |
|---|---|---|
| ![Delay percentiles of URLLC tasks](docs/figures/e2e_percentiles_urllc.png) | ![Delay percentiles of mMTC tasks](docs/figures/e2e_percentiles_mmtc.png) | ![Delay percentiles of eMBB tasks](docs/figures/e2e_percentiles_embb.png) |

*Median (P50) and slowest tasks (P95 and P99). The slow tail is much longer than the mean suggests.*

### Battery

| URLLC | mMTC | eMBB | Smart meters |
|---|---|---|---|
| ![Battery level of URLLC devices](docs/figures/device_battery_ratio_urllc.png) | ![Battery level of mMTC devices](docs/figures/device_battery_ratio_mmtc.png) | ![Battery level of eMBB devices](docs/figures/device_battery_ratio_embb.png) | ![Battery level of smart meters](docs/figures/smart_meter_battery_drain_all_models.png) |

*Device battery level after a device becomes active. For eMBB it depends on the policy, because computing a large task on the device uses far more energy than sending it.*

## Extending the Simulator

| To add | Where to start |
|---|---|
| A scheduling policy | Write a class based on `BasePolicy` in `scheduler/models/`, add it to `create_policy()` in `scheduler/common/model_factory.py`, and put its name in `RUN_MODELS` |
| A device type | `config/devices_config.py` |
| Other server sizes or numbers | `SERVER_CONFIG` in `config/config.py` |
| Other reward weights or deadlines | `PRIORITY_PROFILES` in `config/config.py`, and the matching deadlines in `config/scenarios.py` |
| MEC collaboration | `action_server()` in `scheduler/common/common_servers.py` (see [Execution Tiers](#execution-tiers)) |

A policy needs only one method to start, `select_action(state, mask)`, which returns the number of the chosen action. A learning policy also implements `learn()`, `save()` and `load()`. `scheduler/models/random_policy.py` is the shortest example.

## Known Limits

- **UAV backhaul range:** the radio link between a UAV base station and its ground MEC site only reaches about 5.6 km from a UAV that sends with 1 W, and patrolling UAVs can be farther away. In a short random-policy test on version 1.2 (seed 42, 40 rounds, up to 30 devices), 53 of 196 cloud offloads (27%) failed with `channel_outage` for this reason. No UAV or MEC offload failed this way.
- **Task-generating UAVs:** a UAV device that connects to a ground station is still attached with a path-loss exponent of 2.2 but served with 2.8. The test above had no such device.
- **Queue order:** tasks join a server queue in the order they are scheduled, not strictly in arrival order. In one trial, run before the UAV link rules were corrected, the mean wait was 41 ms, against 30 ms with strict arrival order. No deadline result changed.
- **Learning:** DQN and Double DQN learn from the next decision. Q-learning, PPO and A2C still treat every decision as a single step.
- UAV base stations that are recharging are still offered to the policy, and an empty battery does not stop a device or UAV.
- Cost has almost no effect on the reward.
- The default city adds 81 access-only ground base stations beside the 2 MEC sites.
- The "completed" count of `tools/aggregate_seeds.py` leaves out tasks that ran on the device itself.
- **MEC collaboration** has no default rule for choosing the second server (see [Execution Tiers](#execution-tiers)).
- **Live map icons:** the live map needs the icons in `live/assets/`; without the building icons it is not drawn correctly and reports an error for every frame. Simulation runs without the map, and the tests, do not need them.
- `tools/generate_ieee_plot_examples.py` draws sample plot layouts from made-up numbers. Its output is not a simulation result.
- The training windows were not tested in this version.
- Load only model files that you trust; PyTorch and pickle files can run code when opened.

## GitHub Short Description

AI-driven smart city edge simulator for mobility-aware task offloading across MEC, UAV base stations, Metro Edge, and Cloud infrastructure.

## Suggested GitHub Topics

```text
edge-computing
mec
smart-city
task-offloading
reinforcement-learning
ppo
mobility-aware
cloud-computing
iot-simulation
metro-edge
resource-management
python-simulator
```

## Licence

The source code is released under the [MIT License](LICENSE): anyone may use, change and extend it, provided the copyright and licence notice is kept.

The icons in `live/assets/` are not covered by this licence. See the [icon notice](live/assets/NOTICE.md).

The figures in `docs/figures/` also appear in the related paper and are not covered by the MIT licence either. See the [figure notice](docs/figures/NOTICE.md).

## Citation

If you use SmartCityEdgeSim in academic work, please cite the related paper or repository release when available.

## Author

Dr. Afzal Badshah  
Department of Software Engineering, University of Sargodha  
Website: https://afzalbadshah.com/

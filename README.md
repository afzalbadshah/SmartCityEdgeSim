# SmartCityEdgeSim

**SmartCityEdgeSim** is a Python-based simulation framework for AI-driven task offloading in smart city edge computing environments. It models mobile IoT devices, ground MEC servers, UAV base stations, Metro Edge infrastructure and Cloud resources to evaluate intelligent scheduling decisions under mobility, congestion and resource constraints.

This README describes **version 1.3**, the version used in the related paper. Earlier versions are on the [releases page](https://github.com/afzalbadshah/SmartCityEdgeSim/releases).

<img width="2652" height="2224" alt="SmartCityEdgeSimPy" src="https://github.com/user-attachments/assets/0bbb5a55-d70c-4e1e-a83d-52f59d682ea5" />

*Overview figure from the first release.*

## About

SmartCityEdgeSim is a discrete-round simulator (one round is 5 seconds) of a 10 km x 10 km city. In every round the active devices move, attach to a radio access point and create a task. A scheduling policy decides where each task runs. The task is then split into packets, sent hop by hop, computed on the chosen server and written to a CSV file with its delay, energy, cost and deadline result.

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

## System Architecture

```text
SmartCityEdgeSim/
├── applications/      # Main entry point
├── config/            # All settings: run, servers, workload, radio, topology, power, tariffs
├── core/              # Simulation loop, task execution, network runtime, reporting
├── docs/              # Guide to the packet execution path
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

The server queue was compared with M/M/1 and M/M/c theory. The mean wait was within 2.5% of theory in the cases tested (load 0.5 and 0.8).

## Tests

```bash
python -m unittest discover -s tests
```

The suite has 311 tests and takes about one minute.

## Metrics Logged

- Execution tier, server and wireless access point
- Access, transmission, propagation, link-queue, server-queue and processing delay
- Deadline result and the reason for a failure
- Device, network and compute energy
- Processing and transmission cost
- CPU, memory and storage utilization, and congestion
- Signal strength, SINR, handovers and outages
- Reward and training loss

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

## Citation

If you use SmartCityEdgeSim in academic work, please cite the related paper or repository release when available.

## Author

Dr. Afzal Badshah  
Department of Software Engineering, University of Sargodha  
Website: https://afzalbadshah.com/

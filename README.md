# HRL-TSCH: Hierarchical reinforcement learning TSCH scheduler for IIoT

[![License: BSD 3-Clause](https://img.shields.io/badge/license-BSD%203--Clause-brightgreen.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTCCN.2024.3408459-blue)](https://doi.org/10.1109/TCCN.2024.3408459)

Reference implementation for the paper *HRL-TSCH: A Hierarchical Reinforcement
Learning-based TSCH Scheduler for IIoT* (IEEE Transactions on Cognitive
Communications and Networking, 2024).

This is research code. It extends the
[ELISE SDN controller](https://github.com/fdojurado/SDWSN-controller), which
runs the centralised TSCH network, with a two-level agent: a high-level policy
picks a link and whether to add or remove a cell for it, and low-level
policies pick the cell (channel and timeslot) to add or remove.

## Where the HRL-TSCH code is (branch `elise-results`, the default)

| Path | What it is |
|---|---|
| `sdwsn_controller/reinforcement_learning/hrl/` | Gym environments: `high_level_env.py`, `add_link_env.py`, `remove_link_env.py` |
| `sdwsn_controller/reinforcement_learning/hrl/pre_trained/` | Pretrained agents (`high_level.zip`, `add.zip`, `remove.zip`) |
| `sdwsn_controller/reinforcement_learning/hrl_reward_processing.py` | Reward for the hierarchical agent |
| `tutorials/reinforcement-learning/hrl/hrl.py` | Train or run one level: `--env {high_level,add,remove}`, `--train`, `--cooja`, `--contiki <path>` |
| `tutorials/reinforcement-learning/hrl/automated_results.py` | Runs the evaluation and writes results (`--model`, `--tsch_schedules_folder`, `--orchestra` for the baseline) |
| `tutorials/reinforcement-learning/hrl/schedules*/` | TSCH schedules used in the paper's evaluation |

The `*.json` files next to the scripts are the controller configurations.
`docker.json` runs Cooja in Docker and is the one used below.

## Quick start

You need Git, Python 3.10 and Docker. The simulated nodes only compile for
x86-64, so Cooja runs in a container. This also works on Apple Silicon Macs,
where Docker emulates x86-64.

**1. Get the code.** The `contiki-ng` submodule has the node firmware.

```bash
git clone --recurse-submodules https://github.com/fdojurado/HRL-TSCH
cd HRL-TSCH
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**2. Build the Cooja image.** It is the Contiki-NG image with Java 17.

```bash
docker build --platform linux/amd64 -t hrl-tsch-cooja docker
```

**3. Simulate one of the paper's schedules.** The three numbers in the file name
are the weights for power, delay and throughput. This one favours low power.

```bash
cd tutorials/reinforcement-learning/hrl
mkdir one-schedule
cp "schedules/ts_(0.8, 0.1, 0.1).csv" one-schedule/
python automated_results.py --cooja --config docker.json \
    --contiki ../../../contiki-ng \
    --tsch_schedules_folder one-schedule --output results
python summarise.py results/*.csv
```

It simulates 40 minutes of network time, which took two to three minutes on an
Apple M2 Pro. The log is written to `results/` at the end. Use
`--tsch_schedules_folder schedules` to run the six schedules of the paper, one
after the other.

**4. Compare with Orchestra.** Add `--orchestra` and use another output folder.

```bash
python automated_results.py --cooja --orchestra --config docker.json \
    --contiki ../../../contiki-ng \
    --tsch_schedules_folder one-schedule --output results-orchestra
python summarise.py results-orchestra/*.csv
```

One run of each gave:

| | Packet loss | Latency | Power |
|---|---|---|---|
| HRL-TSCH (0.8, 0.1, 0.1) | 11.1 % | 139 ms | 9.01 mW |
| Orchestra | 58.8 % | 216 ms | 8.08 mW |

Your numbers will differ a little, because the time at which the controller
installs the schedule depends on your computer.

**5. Ask the pretrained agent for a schedule.** Cooja starts only to discover the
network. The agent then builds a schedule for each of three sets of weights and
prints it.

```bash
python hrl.py --env high_level --config docker.json \
    --contiki ../../../contiki-ng \
    --model ../../../sdwsn_controller/reinforcement_learning/hrl/pre_trained/high_level.zip
```

If a run seems stuck at "Simulation compilation error, starting over", stop it
with Ctrl+C and read the end of the container's output with `docker logs`. The
controller retries forever and does not show the compiler error.

## Paper version and known issues

The exact code used for the paper is tagged
[`tccn-2024`](https://github.com/fdojurado/HRL-TSCH/tree/tccn-2024).
That tag points to an older `contiki-ng` commit without the simulation files.
The firmware that matches the paper (12-byte packets, Orchestra slotframe of 11)
is commit `b45e25df` of the `MSF` branch, which the submodule uses now.

Commits after that tag are fixes found when the code was reviewed for release:

- **Low-level observation (fixed after `tccn-2024`).** In the paper version,
  `HighLevelEnv.step()` built the low-level observation only on the first step
  of an episode and then reused the observation returned by the previous
  low-level step. From the second step on, the add/remove agents therefore
  chose a cell using the previous link's state. The schedules evaluated in the
  paper were measured in Cooja and those measurements stand, but the search
  that produced them ran with this behaviour.
- **Reward on a failed low-level action.** When the low-level agent's action
  fails, the high-level step still returns the +2 earned by its earlier checks
  before ending the episode. This is unchanged.
- **`evaluation_user_requirements` in `hrl.py`** keeps the best single-step
  reward across all episodes (not per episode), and sets the user requirements
  after `reset()`, so the first action sees the previous requirements. It now
  reports when no positive-reward step is found instead of crashing.
- **Fixed topology.** The high-level action set is written for the paper's
  10-node topology (`pairs` in `high_level_env.py`); other networks need it
  changed.

## Citation

```bibtex
@article{jurado2024hrltsch,
  title   = {{HRL-TSCH}: A Hierarchical Reinforcement Learning-based {TSCH} Scheduler for {IIoT}},
  author  = {Jurado-Lasso, F. Fernando and Orfanidis, Charalampos and Jurado, Jesus Fabian and Fafoutis, Xenofon},
  journal = {IEEE Transactions on Cognitive Communications and Networking},
  year    = {2024},
  volume  = {10},
  number  = {6},
  pages   = {2102--2118},
  doi     = {10.1109/TCCN.2024.3408459}
}
```

---

## About the ELISE controller this builds on

ELISE is built upon multidisciplinary research efforts of Software-Defined Networking (SDN), Wireless Sensor Networks (WSNs), and Machine Learning (ML).

The ELISE project comprises two main components: [SDWSN Network OS](https://github.com/fdojurado/contiki-ng) and the SDWSN controller.

## SDWSN Controller

The SDWSN controller features the main functionalities described below:

* Multiple controller types including a container controller for the Cooja network simulator (Only docker is supported) and a controller for FIT IoT LAB platforms.
* A Reinforcement learning module to manage the environment, reward processing, and so on.
* A MongoDB database that stores network information.
* TSCH module for designing and building schedules.
* Routing module to manage routing paths of the SDWSN.
* Serial interface that handles the communication with the sink node of the SDWSN.
* Packet processing module that contains a packet dissector to pack and unpack packets from the SDWSN.
* A network reconfiguration module that handles the configuration functions of the network.

## SDWSN Network OS

The SDWSN protocol, also called "**Contiki-NG-SDWSN**", is the protocol that runs on the network infrastructure or constrained devices and on the edge controller. More info can be found at https://github.com/fdojurado/contiki-ng


This repository has all components added as submodules, and it also has scripts to automate experiments in the FIT IoT LAB platform. 

## Documentation

* GitHub repository: https://github.com/fdojurado/SDWSN-controller
* GitHub repository: https://github.com/fdojurado/contiki-ng
* Documentation: https://github.com/fdojurado/SDWSN-controller/wiki
<!-- * Web site: http://contiki-ng.org -->
<!-- * Nightly testbed runs: https://contiki-ng.github.io/testbed -->


## License

[BSD 3-Clause License](LICENSE)

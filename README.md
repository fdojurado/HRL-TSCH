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

This section is also available as a
[step-by-step guide](https://fdojurado.github.io/notes/hrl-tsch-quick-start/),
with the time each step takes, the expected output and common errors.

You need Git, Python 3.10 and Docker. The simulated nodes only compile for
x86-64, so Cooja runs in a container. This also works on Apple Silicon Macs,
where Docker emulates x86-64. Have about 10 GB of free disk: 2 GB for the code
and the Python packages, and 6 GB for the Docker image.

Some terms: [Cooja](https://docs.contiki-ng.org/) is the network simulator of
Contiki-NG. TSCH divides time into slots, and a slotframe is a group of slots
that repeats. A cell is one slot on one channel, given to one link. Orchestra is
the TSCH scheduler used as the baseline.

**1. Get the code.** The `contiki-ng` submodule has the node firmware.

```bash
git clone --recurse-submodules https://github.com/fdojurado/HRL-TSCH
cd HRL-TSCH
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**2. Build the Cooja image.** It is the Contiki-NG image with
Java 17. The first build downloads the base image, which takes a while.

```bash
docker build --platform linux/amd64 -t hrl-tsch-cooja docker
```

**3. Simulate one of the paper's schedules.** The three numbers in the file name
are the weights for power, delay and throughput. This one gives most weight to
power.

```bash
cd tutorials/reinforcement-learning/hrl
mkdir -p one-schedule
cp "schedules/ts_(0.8, 0.1, 0.1).csv" one-schedule/
python automated_results.py --cooja --config docker.json \
    --contiki ../../../contiki-ng \
    --tsch_schedules_folder one-schedule --output results
python summarise.py results/*.csv
```

It simulates 40 minutes of network time, which took two to three minutes on an
Apple M2 Pro. The log is written to `results/` at the end. Use
`--tsch_schedules_folder schedules` to run the six schedules of the paper, one
after the other. Run one simulation at a time, because they share port 60001.
The warning "No MQTT instance running" is harmless.

`summarise.py` starts measuring 30 s after the last schedule is installed. It
prints the packet loss, the latency of the packets that arrive and the power, each
averaged per node and then over the nodes, as in the paper.

**4. Compare with Orchestra.** Stay in the same folder, add `--orchestra` and use
another output folder. The script still needs a schedules folder and names the
output after it, but Orchestra builds its own schedule, with 11 slots.

```bash
python automated_results.py --cooja --orchestra --config docker.json \
    --contiki ../../../contiki-ng \
    --tsch_schedules_folder one-schedule --output results-orchestra
python summarise.py results-orchestra/*.csv
```

Two runs of each gave:

| | Packet loss | Mean latency | Power |
|---|---|---|---|
| HRL-TSCH (0.8, 0.1, 0.1) | 11.1 % and 10.5 % | 141 and 150 ms | 9.01 and 9.01 mW |
| Orchestra | 58.8 % and 56.4 % | 296 and 292 ms | 8.08 and 8.10 mW |

HRL-TSCH uses about 1 mW more than Orchestra and loses far fewer packets, as in
the paper (Figs. 6 and 7). The low-power weights save power compared with the
other HRL-TSCH schedules, not with Orchestra. These runs do not use link-layer
retransmissions (`TSCH_CONF_MAC_MAX_FRAME_RETRIES` in `project-conf.h`). In the
paper, enabling them lowers the loss of HRL-TSCH, but not that of Orchestra
(Fig. 7).

Your numbers will differ, because the time at which the controller installs the
schedule depends on your computer.

**5. Ask the pretrained agent for a schedule.** Without `--cooja`, Cooja starts
only to discover the network, and the agent then works with the analytical
model. This takes one to two minutes.

```bash
python hrl.py --env high_level --config docker.json \
    --contiki ../../../contiki-ng \
    --model ../../../sdwsn_controller/reinforcement_learning/hrl/pre_trained/high_level.zip
```

Look for the three lines that start with `User requirements:`, for the weights
(0.4, 0.4, 0.2), (0.2, 0.4, 0.4) and (0.4, 0.2, 0.4). Each is followed by the
model's estimates (power in uW, delay in ms) and the schedule. Rows are
timeslots, columns are channels, and `(3.0-1.0)` means that node 3 sends to
node 1. The estimates are not Cooja measurements, so do not compare them with
steps 3 and 4. There is no script yet to turn this output into a CSV file for
step 3.

Each run leaves a stopped container. List them with
`docker ps -a --filter ancestor=hrl-tsch-cooja` and remove them with
`docker rm <id>`.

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
- **`MAKE_WITH_SDN_ORCHESTRA=0`** in the Orchestra simulation file selects the
  distributed Orchestra baseline, and `1` selects the centralised scheduler. The
  name is misleading.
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

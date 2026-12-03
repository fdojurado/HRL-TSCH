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

The `*.json` files next to the scripts are the controller configurations. Set
`contiki.source` to your own Contiki-NG-SDWSN checkout (the `contiki-ng`
submodule) before running.

```bash
git clone --recurse-submodules https://github.com/fdojurado/HRL-TSCH
cd HRL-TSCH
pip install -e .
```

## Paper version and known issues

The exact code used for the paper is tagged
[`tccn-2024`](https://github.com/fdojurado/HRL-TSCH/tree/tccn-2024).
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

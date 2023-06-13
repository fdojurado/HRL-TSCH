#!/usr/bin/python3
#
# Copyright (C) 2022  Fernando Jurado-Lasso <ffjla@dtu.dk>

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
import os
import sys
import pandas as pd
import random


from sdwsn_controller.config import SDWSNControllerConfig, CONTROLLERS
from sdwsn_controller.reinforcement_learning.wrappers\
    import SaveOnBestTrainingRewardCallback


from sdwsn_controller.tsch.schedule import cell_type

from sdwsn_controller.reinforcement_learning.hrl import common

from stable_baselines3.common.monitor import Monitor

import numpy as np

import shutil

from rich.logging import RichHandler

import logging.config

from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.monitor import Monitor

TRAIN = 1
# CONFIG_FILE = "hrl.json"
TRAINED_MODEL = None
# get the path of this example
SELF_PATH = os.path.dirname(os.path.abspath(__file__))
# Config file
CONFIG_FILE = os.path.normpath(os.path.join(
    SELF_PATH, "hrl_hc.json"))
# get path of the pre_trained models
REPO_PATH = os.path.dirname(os.path.dirname(os.path.dirname(SELF_PATH)))
PRE_TRAINED_PATH = os.path.normpath(os.path.join(
    REPO_PATH, "sdwsn_controller", "reinforcement_learning", "hrl", "pre_trained"))
# TRAINED_MODEL = os.path.normpath(os.path.join(
#     SELF_PATH, "trained_model", "best_model.zip"))
# TRAINED_MODEL = os.path.normpath(os.path.join(
#     PRE_TRAINED_PATH, "sf_17", "remove_link", "new_env", "remove.zip"))
# TRAINED_MODEL = os.path.normpath(os.path.join(
#     PRE_TRAINED_PATH, "sf_17", "high_level", "model.zip"))


def add_link(src, dst, ch, ts, controller):
    src = controller.network.nodes_get(src)
    src.tsch_add_link(
        cell_type.UC_TX, ch=ch, ts=ts, dst=dst)
    dst = controller.network.nodes_get(dst)
    dst.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts)
    controller.send_tsch_schedules()
    controller.wait()


def evaluation(env, model_path, controller):

    routing_protocol_class = common.ROUTING_PROTOCOLS["ShortestPath"]
    # Reset the state of the environment to an initial state
    controller.router = routing_protocol_class(controller.network)

    controller.reset()
    controller.wait()
    # We get the network links, useful when calculating the routing
    G = controller.get_network_links()
    paths = controller.compute_routes(G)
    controller.compute_tsch_schedule(
        paths, 17)
    controller.user_requirements = (0, 1, 0)
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    print(f"Metrics: {metrics}")

    controller.send_tsch_schedules()
    controller.wait()
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 0.1: {metrics}")
    # Reduced delay schedule
    acc_reward = 0
    acc_delay_mean = 0
    acc_delay_wam = 0
    # for i in range(7):
    add_link(2, 1, 0, 8, controller)
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 1: {metrics}")
    acc_reward += metrics["reward"]
    acc_delay_mean += metrics["delay_mean"]
    acc_delay_wam += metrics["delay_wam"]

    controller.send_tsch_schedules()
    controller.wait()
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 1.1: {metrics}")

    add_link(3, 1, 0, 0, controller)
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 2: {metrics}")
    acc_reward += metrics["reward"]
    acc_delay_mean += metrics["delay_mean"]
    acc_delay_wam += metrics["delay_wam"]

    controller.send_tsch_schedules()
    controller.wait()
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 2.1: {metrics}")

    add_link(4, 3, 0, 7, controller)
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 3: {metrics}")
    acc_reward += metrics["reward"]
    acc_delay_mean += metrics["delay_mean"]
    acc_delay_wam += metrics["delay_wam"]

    controller.send_tsch_schedules()
    controller.wait()
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 3.1: {metrics}")

    print(f"Acc reward: {acc_reward}")
    print(f"Acc delay mean: {acc_delay_mean}")
    print(f"Acc delay wam: {acc_delay_wam}")

    acc_reward = 0
    acc_delay_mean = 0
    acc_delay_wam = 0
    print("------------------")
    # We get the network links, useful when calculating the routing
    G = controller.get_network_links()
    paths = controller.compute_routes(G)
    controller.compute_tsch_schedule(
        paths, 17)
    add_link(2, 1, 1, 13, controller)
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 1: {metrics}")
    acc_reward += metrics["reward"]
    acc_delay_mean += metrics["delay_mean"]
    acc_delay_wam += metrics["delay_wam"]

    add_link(2, 1, 0, 4, controller)
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 2: {metrics}")
    acc_reward += metrics["reward"]
    acc_delay_mean += metrics["delay_mean"]
    acc_delay_wam += metrics["delay_wam"]

    add_link(2, 1, 0, 12, controller)
    metrics = common.get_reward(controller=controller)
    controller.network.tsch_print()
    print(f"Metrics 3: {metrics}")
    acc_reward += metrics["reward"]
    acc_delay_mean += metrics["delay_mean"]
    acc_delay_wam += metrics["delay_wam"]

    print(f"Acc reward: {acc_reward}")
    print(f"Acc delay mean: {acc_delay_mean}")
    print(f"Acc delay wam: {acc_delay_wam}")


def main():
    """
    This test the training, loading and testing of RL env.
    We dont use DB to avoid reducing the processing speed
    """
    # -------------------- Create logger --------------------
    logger = logging.getLogger('main')

    formatter = logging.Formatter(
        '%(asctime)s - %(message)s')
    logger.setLevel(logging.DEBUG)

    stream_handler = RichHandler(rich_tracebacks=True)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logFilePath = "my.log"
    formatter = logging.Formatter(
        '%(asctime)s | %(name)s |  %(levelname)s: %(message)s')
    file_handler = logging.handlers.TimedRotatingFileHandler(
        filename=logFilePath, when='midnight', backupCount=30)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    # ----------------- RL environment, setup --------------------
    # Directory to save logs and trained model
    monitor_log_dir = os.path.normpath(os.path.join(
        SELF_PATH, "trained_model"))
    # Monitor the environment
    log_dir = './tensorlog/'
    os.makedirs(log_dir, exist_ok=True)
    # Monitor the environment
    # monitor_log_dir = './trained_model_2_1_two/'
    os.makedirs(monitor_log_dir, exist_ok=True)
    # -------------------- setup controller ---------------------
    config = SDWSNControllerConfig.from_json_file(CONFIG_FILE)
    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)
    # ----------------- RL environment ----------------------------
    train_env = controller.reinforcement_learning.env
    train_env = Monitor(train_env, monitor_log_dir)
    # Train the agent
    best_model = SaveOnBestTrainingRewardCallback(
        check_freq=100, log_dir=monitor_log_dir)

    evaluation(env=train_env, model_path=TRAINED_MODEL,
               controller=controller)
    controller.stop()
    # Delete folders
    # try:
    #     shutil.rmtree(output_folder)
    # except OSError as e:
    #     print("Error: %s - %s." % (e.filename, e.strerror))
    # try:
    #     shutil.rmtree(log_dir)
    # except OSError as e:
    #     print("Error: %s - %s." % (e.filename, e.strerror))


if __name__ == '__main__':
    main()
    sys.exit(0)

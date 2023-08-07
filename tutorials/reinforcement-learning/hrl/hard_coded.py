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


def get_metrics_df(metrics, column_names):
    df = pd.DataFrame(
        [[metrics["rx"], metrics["tx"], metrics["power"], metrics["cooja_power"],
            metrics["delay"], metrics["cooja_delay"], metrics["packet_loss"], metrics["cooja_packet_loss"]]],
        columns=column_names)
    return df


def add_link(src, dst, ch, ts, controller):
    src = controller.network.nodes_get(src)
    src.tsch_add_link(
        cell_type.UC_TX, ch=ch, ts=ts, dst=dst)
    dst = controller.network.nodes_get(dst)
    dst.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts, dst=src.id)


def step(controller, df, column_names):
    controller.network.tsch_print()
    controller.send_tsch_schedules()
    controller.wait()
    metrics = common.get_reward(controller=controller)
    metrics_df = get_metrics_df(metrics, column_names)
    df = pd.concat([df, metrics_df], ignore_index=True)
    print(df.to_string())
    return df


def average_metrics(df, column_names):
    # Get the last No. Rx
    no_rx = df["No. Rx"].iloc[-1]
    # Get the last No. Tx
    no_tx = df["No. Tx"].iloc[-1]
    # Average the power which is the mean
    power = df["cooja_power"].mean()
    # Create a new dataframe with the average
    avg_df = pd.DataFrame(
        [[no_rx, no_tx, power]],
        columns=column_names)
    return avg_df


def approximation(controller, column_names, column_names_cooja, df, df_cooja):
    print("-------------------Metrics 1 ----------------")
    add_link(src=4, dst=3, ch=0, ts=12, controller=controller)
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 1.2 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    # Average the metrics
    print("-------------------Metrics 1.3 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    # Average the metrics
    print("-------------------Metrics 1.4 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    # Average the metrics
    print("-------------------Average ----------------")
    df_avg = average_metrics(df=df, column_names=column_names_cooja)
    df_cooja = pd.concat([df_cooja, df_avg], ignore_index=True)
    print(df_cooja.to_string())
    # Lets add the second link, lets first drop df
    df = df.drop(df.index)
    print("-------------------Metrics 2 ----------------")
    add_link(src=4, dst=3, ch=0, ts=7, controller=controller)
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 2.2 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 2.3 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 2.4 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    # Average the metrics
    print("-------------------Average ----------------")
    df_avg = average_metrics(df=df, column_names=column_names_cooja)
    df_cooja = pd.concat([df_cooja, df_avg], ignore_index=True)
    print(df_cooja.to_string())
    # Lets add the third link, lets first drop df
    df = df.drop(df.index)
    print("-------------------Metrics 3 ----------------")
    add_link(src=4, dst=3, ch=0, ts=5, controller=controller)
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 3.2 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 3.3 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    print("-------------------Metrics 3.4 ----------------")
    df = step(controller=controller, df=df, column_names=column_names)
    # Average the metrics
    print("-------------------Average ----------------")
    df_avg = average_metrics(df=df, column_names=column_names_cooja)
    df_cooja = pd.concat([df_cooja, df_avg], ignore_index=True)
    print(df_cooja.to_string())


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
    # Create dataframe to log the metrics
    column_names = ["No. Rx", "No. Tx", "power", "cooja_power",
                    "delay", "cooja_delay", "packet_loss", "cooja_packet_loss"]
    df = pd.DataFrame(columns=column_names)
    # Create dataframe to log No. Rx cooja_power
    column_names_cooja = ["No. Rx", "No. Tx", "cooja_power"]
    df_cooja = pd.DataFrame(columns=column_names_cooja)
    print("----------------(0.4, 0.4, 0.2)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=10, dst=6, ch=0, ts=1, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=4, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=5, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=7, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=8, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=10, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=11, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=14, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=15, controller=controller)
    # add_link(src=6, dst=3, ch=0, ts=10, controller=controller)
    # add_link(src=3, dst=1, ch=0, ts=13, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.2, 0.4, 0.4)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=8, dst=6, ch=0, ts=0, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=0, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=1, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=3, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=4, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=5, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=6, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=7, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=9, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=10, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=10, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=11, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=13, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=14, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=14, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=15, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=15, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=16, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.4, 0.2, 0.4)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=2, dst=1, ch=1, ts=0, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=2, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=3, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=10, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=11, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=12, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=14, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=15, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.33, 0.33, 0.33)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=8, dst=6, ch=0, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=3, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=4, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=5, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=6, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=8, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=10, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=11, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=14, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=15, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.6, 0.2, 0.2)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=2, dst=1, ch=0, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=3, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=4, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=5, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=6, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=7, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=10, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=11, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=13, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=14, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=15, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.2, 0.6, 0.2)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=9, dst=6, ch=0, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=0, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=1, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=2, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=3, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=4, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=4, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=5, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=7, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=10, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=11, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=12, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=12, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=13, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=14, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=15, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=15, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.2, 0.2, 0.6)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=6, dst=3, ch=0, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=2, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=11, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=11, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=12, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=13, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=14, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=15, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.5, 0.4, 0.1)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=3, dst=1, ch=0, ts=0, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=3, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=6, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=8, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=10, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=11, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=12, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=13, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=14, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=15, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.6, 0.1, 0.3)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=4, dst=1, ch=1, ts=0, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=3, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=5, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=7, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=8, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=8, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=10, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=12, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=15, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.4, 0.3, 0.3)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=8, dst=6, ch=0, ts=0, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=3, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=3, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=8, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=9, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=9, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=14, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=15, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.3, 0.4, 0.3)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=5, dst=3, ch=1, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=3, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=4, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=5, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=7, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=8, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=10, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=11, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=11, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=13, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=14, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=15, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=15, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=16, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.3, 0.3, 0.4)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=3, dst=1, ch=0, ts=0, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=1, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=3, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=4, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=8, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=9, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=10, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=10, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=11, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=13, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=13, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=14, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=15, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.1, 0.6, 0.3)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=5, dst=3, ch=0, ts=0, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=0, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=1, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=1, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=2, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=4, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=5, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=5, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=6, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=8, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=10, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=10, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=11, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=11, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=13, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=14, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=14, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=15, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=15, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=16, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.3, 0.1, 0.6)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=3, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=5, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=6, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=15, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=15, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.6, 0.3, 0.1)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=6, dst=3, ch=1, ts=1, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=3, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=4, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=5, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=6, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=11, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=14, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=15, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.1, 0.3, 0.6)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=4, dst=1, ch=1, ts=0, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=1, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=3, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=4, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=5, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=6, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=7, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=8, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=8, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=9, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=10, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=10, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=11, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=11, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=14, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=14, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=15, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=15, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.3, 0.6, 0.1)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=9, dst=6, ch=0, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=0, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=1, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=2, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=3, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=6, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=7, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=8, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=9, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=10, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=10, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=11, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=11, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=13, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=13, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=14, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=15, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=16, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.1, 0.2, 0.7)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=4, dst=1, ch=0, ts=0, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=2, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=4, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=5, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=6, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=7, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=8, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=8, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=10, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=12, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=13, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=14, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=14, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=15, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=15, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=16, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.2, 0.1, 0.7)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=6, dst=3, ch=1, ts=1, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=3, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=5, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=7, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=11, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=11, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=12, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=14, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.3, 0, 0.7)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=10, dst=6, ch=0, ts=0, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=1, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=2, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=6, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=10, controller=controller)
    add_link(src=3, dst=1, ch=0, ts=12, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.0, 0.3, 0.7)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=4, dst=1, ch=0, ts=0, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=0, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=1, controller=controller)
    add_link(src=2, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=2, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=2, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=3, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=3, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=4, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=5, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=6, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=6, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=7, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=8, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=8, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=10, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=10, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=11, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=8, dst=6, ch=1, ts=12, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=5, dst=3, ch=1, ts=13, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=14, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=15, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=16, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.1, 0.1, 0.8)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=2, dst=1, ch=0, ts=0, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=1, controller=controller)
    add_link(src=6, dst=3, ch=1, ts=3, controller=controller)
    add_link(src=4, dst=1, ch=0, ts=4, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=5, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=7, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=9, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=11, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=12, controller=controller)
    add_link(src=9, dst=6, ch=1, ts=13, controller=controller)
    add_link(src=7, dst=3, ch=0, ts=14, controller=controller)
    add_link(src=10, dst=6, ch=1, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()
    print("----------------(0.2, 0.0, 0.8)--------------------")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    add_link(src=3, dst=1, ch=0, ts=1, controller=controller)
    add_link(src=10, dst=6, ch=0, ts=6, controller=controller)
    add_link(src=3, dst=1, ch=1, ts=6, controller=controller)
    add_link(src=5, dst=3, ch=0, ts=9, controller=controller)
    add_link(src=4, dst=1, ch=1, ts=9, controller=controller)
    add_link(src=8, dst=6, ch=0, ts=10, controller=controller)
    add_link(src=7, dst=3, ch=1, ts=10, controller=controller)
    add_link(src=9, dst=6, ch=0, ts=13, controller=controller)
    add_link(src=6, dst=3, ch=0, ts=14, controller=controller)
    add_link(src=2, dst=1, ch=0, ts=16, controller=controller)
    controller.network.tsch_print()
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We now save the observations with reward None
    metrics = common.get_reward(controller=controller)
    # Log the metrics using concat
    # metrics_df = get_metrics_df(metrics, column_names)
    # df = pd.concat([df, metrics_df], ignore_index=True)
    print(metrics)
    # Print statistics
    controller.network.nodes_stats_print()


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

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


from sdwsn_controller.config import SDWSNControllerConfig, CONTROLLERS
from sdwsn_controller.reinforcement_learning.wrappers\
    import SaveOnBestTrainingRewardCallback

from stable_baselines3.common.monitor import Monitor

import numpy as np

import shutil

from rich.logging import RichHandler

import logging.config

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor


CONFIG_FILE = "hrl.json"
TRAINED_MODEL = None
# TRAINED_MODEL = "./trained_model_2_1"


def train(env, log_dir, callback, model_path=None):
    """
    Just use the PPO algorithm.
    """
    if model_path:
        model = DQN.load(model_path)
    else:
        model = DQN("MlpPolicy",
                    env,
                    learning_rate=0.01,
                    learning_starts=30,
                    target_update_interval=4,
                    buffer_size=2000,
                    batch_size=15,
                    tensorboard_log=log_dir,
                    verbose=1)

    model.learn(total_timesteps=int(10e3),
                tb_log_name='training', callback=callback)
    # Let's save the model
    path = "".join([log_dir, "dqn_link_2_1_sdwsn"])
    model.save(path)

    del model  # remove to demonstrate saving and loading

    return path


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

    logger.addHandler(stream_handler)
    # ----------------- RL environment, setup --------------------
    # Monitor the environment
    log_dir = './tensorlog/'
    os.makedirs(log_dir, exist_ok=True)
    # Monitor the environment
    monitor_log_dir = './trained_model_2_1/'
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
    train(train_env, log_dir, callback=best_model, model_path=TRAINED_MODEL)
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

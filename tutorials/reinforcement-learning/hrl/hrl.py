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
import argparse
import gym

from sdwsn_controller.config import ENV
from sdwsn_controller.config import SDWSNControllerConfig, CONTROLLERS
from sdwsn_controller.reinforcement_learning.wrappers\
    import SaveOnBestTrainingRewardCallback

from stable_baselines3.common.monitor import Monitor

import shutil

from rich.logging import RichHandler

import logging.config

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

# TRAIN = 1
# CONFIG_FILE = "hrl.json"
# TRAINED_MODEL = None
# get the path of this example
SELF_PATH = os.path.dirname(os.path.abspath(__file__))
# Config file
CONFIG_FILE = os.path.normpath(os.path.join(
    SELF_PATH, "add_link.json"))
# get path of the pre_trained models
# REPO_PATH = os.path.dirname(os.path.dirname(os.path.dirname(SELF_PATH)))
# PRE_TRAINED_PATH = os.path.normpath(os.path.join(
#     REPO_PATH, "sdwsn_controller", "reinforcement_learning", "hrl", "pre_trained"))
# TRAINED_MODEL = os.path.normpath(os.path.join(
#     SELF_PATH, "trained_model", "best_model.zip"))
# TRAINED_MODEL = os.path.normpath(os.path.join(
#     PRE_TRAINED_PATH, "sf_17", "add_link", "new_env", "add.zip"))
# TRAINED_MODEL = os.path.normpath(os.path.join(
#     PRE_TRAINED_PATH, "sf_17", "high_level", "model.zip"))


def train(env, log_dir, callback, model_path=None):
    """
    Just use the PPO algorithm.
    """
    if model_path:
        model = PPO.load(model_path, env=env)
    else:
        model = DQN("MlpPolicy",
                    env,
                    learning_rate=0.003,
                    learning_starts=500,
                    target_update_interval=16,
                    buffer_size=30000,
                    batch_size=32,
                    exploration_fraction=0.5,
                    tensorboard_log=log_dir,
                    verbose=1)
        model = PPO("MlpPolicy",
                    env,
                    learning_rate=0.0008,
                    n_steps=128,
                    tensorboard_log=log_dir,
                    verbose=1)

    model.learn(total_timesteps=int(500e3),
                tb_log_name='training', callback=callback)
    # Let's save the model
    path = "".join([log_dir, "dqn_link_2_1_sdwsn"])
    model.save(path)

    del model  # remove to demonstrate saving and loading

    return path


def evaluation(env, model_path, controller):
    model = PPO.load(model_path, env=env)

    # Test the trained agent
    len_avg = 0
    reward_avg = 0
    for i in range(10):
        # Pandas df to store results at each iteration
        obs = env.reset()
        print(f'Observation: {obs}')
        controller.user_requirements = (0.8, 0.1, 0.1)
        done = False
        acc_reward = 0
        # Get last observations non normalized
        while (not done):
            controller.network.tsch_print()
            action, _ = model.predict(obs, deterministic=True)
            print("Action:", action)
            obs, reward, done, info = env.step(int(action))
            print(f"obs: {obs}, reward: {reward} info: {info} done: {done}")
            # Get last observations non normalized
            acc_reward += reward
            # Add row to DataFrame
        # print("Total reward:", acc_reward)
        len_avg += info['episode']['l']
        reward_avg += acc_reward
    print("Average length:", len_avg/10)
    print("Average reward:", reward_avg/10)
    # df.to_csv(output_folder+simulation_name+str(i)+'.csv')
    # run_analysis(simulation_name + str(i), output_folder)


def main(argparse):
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
    config = SDWSNControllerConfig.from_json_file(argparse.config)
    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)
    # Overwrite the contiki source in the config file
    if argparse.contiki:
        controller.__contiki_source = argparse.contiki
    # Overwrite the run in cooja in the config file
    env_class = ENV[config.reinforcement_learning.env]
    env = env_class(
        # config.reinforcement_learning.id,
        config=config,
        controller=controller,
        network=controller.network,
        max_ch=config.tsch.max_channel,
        max_sf=config.tsch.max_slotframe,
        link_src=config.reinforcement_learning.link_src,
        link_dst=config.reinforcement_learning.link_dst,
        run_in_cooja=argparse.cooja
    )
    controller.reinforcement_learning.env = env
    # ----------------- RL environment ----------------------------
    train_env = controller.reinforcement_learning.env
    train_env = Monitor(train_env, monitor_log_dir)
    # Train the agent
    best_model = SaveOnBestTrainingRewardCallback(
        check_freq=100, log_dir=monitor_log_dir)
    if argparse.train:
        train(train_env, log_dir, callback=best_model,
              model_path=argparse.model)
    else:
        evaluation(env=train_env, model_path=argparse.model,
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
    parser = argparse.ArgumentParser(
        description='Test the training, loading and testing of RL env.')
    parser.add_argument('--train', action='store_true',
                        help='Train the model')
    parser.add_argument('--config', type=str, default=CONFIG_FILE,
                        help=f'Config file. Default: {CONFIG_FILE}')
    parser.add_argument('--model', type=str, default=None,
                        help='Trained model')
    parser.add_argument('--contiki', type=str, default=None,
                        help='Contiki source code')
    parser.add_argument('--cooja', action='store_true',
                        help='Run in Cooja')
    args = parser.parse_args()
    main(argparse=args)
    sys.exit(0)

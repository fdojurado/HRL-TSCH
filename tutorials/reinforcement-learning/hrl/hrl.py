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

# py hrl.py --config ./high_level.json --model ../../../sdwsn_controller/reinforcement_learning/hrl/pre_trained/sf_17/high_level/model.zip --cooja --contiki ~/contiki-ng


import os
import sys
import argparse
import pandas as pd

from sdwsn_controller.config import SDWSNControllerConfig, CONTROLLERS
from sdwsn_controller.reinforcement_learning.wrappers\
    import SaveOnBestTrainingRewardCallback

from stable_baselines3.common.monitor import Monitor

import shutil

from rich.logging import RichHandler

import logging.config

from stable_baselines3 import DQN, DQN
from stable_baselines3.common.monitor import Monitor
from sdwsn_controller.reinforcement_learning.hrl import common

from typing import List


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


def train(env, tensorlog, callback, monitor_log_dir, controller, type_of_env, model_path=None):
    """
    Just use the DQN algorithm.
    """
    if model_path:
        # path = "".join([monitor_log_dir, "/best_model.zip"])
        buffer_path = "".join([monitor_log_dir, "/buffer"])
        # Single loop training. 1K steps per training
        model = DQN.load(model_path)
        # If the buffer file (.pkl) exists, load it
        if os.path.exists(buffer_path+".pkl"):
            print("Loading replay buffer")
            model.load_replay_buffer(buffer_path)
        env.stop()
        model.set_env(env)
        model._last_obs = None
        model.learn(total_timesteps=int(1100), log_interval=4,
                    reset_num_timesteps=False,
                    callback=callback)
        model.save_replay_buffer(buffer_path)

        controller.stop()

    else:
        # Parameters for the add link env
        if type_of_env == 'add':
            model = DQN("MlpPolicy",
                        env,
                        learning_rate=0.001,
                        exploration_fraction=0.7,
                        # Replay buffer size (default: 1000000)
                        target_update_interval=100,
                        # Discount factor (default: 0.99)
                        gamma=0.80,
                        batch_size=512,
                        learning_starts=5000,
                        tensorboard_log=tensorlog,
                        verbose=1)
            model.learn(total_timesteps=int(5e5),
                        tb_log_name='training', callback=callback)
        # Parameters for the remove link env
        if type_of_env == 'remove':
            model = DQN("MlpPolicy",
                        env,
                        learning_rate=0.001,
                        exploration_fraction=0.7,
                        # Replay buffer size (default: 1000000)
                        target_update_interval=100,
                        # Discount factor (default: 0.99)
                        gamma=0.8,
                        # train_freq=4,
                        batch_size=512,
                        learning_starts=5000,
                        tensorboard_log=tensorlog,
                        verbose=1)
            model.learn(total_timesteps=int(5e5),
                        tb_log_name='training', callback=callback)
        # Parameters for the high level env
        if type_of_env == 'high_level':
            model = DQN("MlpPolicy",
                        env,
                        learning_rate=0.001,
                        exploration_fraction=0.7,
                        # Replay buffer size (default: 1000000)
                        target_update_interval=100,
                        # Discount factor (default: 0.99)
                        gamma=0.8,
                        # train_freq=4,
                        batch_size=512,
                        learning_starts=5000,
                        tensorboard_log=tensorlog,
                        verbose=1)

            model.learn(total_timesteps=int(5e5),
                        tb_log_name='training', callback=callback)
        # Let's save the model
        # path = "".join([monitor_log_dir, "dqn_link_2_1_sdwsn"])
        # model.save(path)
        # Let's save the buffer too
        # buffer_path = "".join([monitor_log_dir, "/buffer"])
        # model.save_replay_buffer(buffer_path)

    # del model  # remove to demonstrate saving and loading

    # controller.stop()

    # # Load model
    # model = DQN.load(path)
    # model.load_replay_buffer(buffer_path)
    # env.stop()
    # model.set_env(env)
    # print(f" env running1: {env.env_running}")
    # env.env_running = False
    # print(f" env running2: {env.env_running}")
    # model.env.env_running = False
    # # Load buffer

    # # env.reset()
    # model._last_obs = None
    # model.learn(total_timesteps=int(3e3), log_interval=4, reset_num_timesteps=False)

    return


def evaluation(env, model_path, controller):
    model = DQN.load(model_path, env=env)
    # Create a pandas dataframe to store the results
    # The columns are alpha, beta, gamma,
    # action, info['power], info['cooja_power'],
    # info['delay'], info['cooja_delay'], info['packet_loss'],
    # info['cooja_packet_loss'], reward, done
    column_names = ['alpha', 'beta', 'gamma',
                    'action', 'power', 'cooja_power', 'delay',
                    'cooja_delay', 'throughput',
                    'reward',
                    'done']
    df = pd.DataFrame(columns=column_names)
    # Test the trained agent
    len_avg = 0
    reward_avg = 0
    episodes = 10
    for i in range(episodes):
        # Clear the DataFrame by dropping all rows
        df = df.drop(df.index)
        # Pandas df to store results at each iteration
        obs, info = env.reset()
        controller.network.tsch_print()
        # Link to add/remove
        link = env.link
        print(f'Link at reset: {link}')
        # Add the initial observation to the dataframe
        results = [info['alpha'], info['beta'], info['gamma'],
                   'reset', info['power'], info['cooja_power'],
                   info['delay'], info['cooja_delay'],
                   info['throughput'],
                   0, False]
        results_df = pd.DataFrame([results], columns=column_names)
        df = pd.concat([df, results_df], ignore_index=True)
        print(df.to_string())
        # print(f'Observation: {obs}')
        # controller.user_requirements = (1, 0, 0)
        done = False
        acc_reward = 0
        # Get last observations non normalized
        while (not done):
            action, _ = model.predict(obs, deterministic=True)
            # print what type is the action variable
            # print(f"Action: {action}")
            # Get action dictionary from the action space
            action_type = "add" if env.actions_dict[int(
                action)].action == 0 else "remove"
            action_src = env.actions_dict[int(action)].src
            action_dst = env.actions_dict[int(action)].dst
            # print
            print(
                f"Action number: {action}, action type: {action_type}, src: {action_src}, dst: {action_dst}")
            obs, reward, done_action, truncated, info = env.step(int(action))
            done = True if done_action or truncated else False
            # Concatenate the results to the pandas dataframe
            results = [info['alpha'], info['beta'], info['gamma'],
                       action, info['power'], info['cooja_power'],
                       info['delay'], info['cooja_delay'],
                       info['throughput'],
                       reward, done]
            results_df = pd.DataFrame([results], columns=column_names)
            df = pd.concat([df, results_df], ignore_index=True)
            # print(f"obs: {obs}, reward: {reward} info: {info} done: {done}")
            controller.network.tsch_print()
            # Print the pandas dataframe
            print(df.to_string())
            # Get last observations non normalized
            acc_reward += reward
            # Add row to DataFrame
        # print("Total reward:", acc_reward)
        len_avg += info['episode']['l']
        reward_avg += acc_reward
    print("Average length:", len_avg/episodes)
    print("Average reward:", reward_avg/episodes)
    # df.to_csv(output_folder+simulation_name+str(i)+'.csv')
    # run_analysis(simulation_name + str(i), output_folder)

# Evaluate given a set of user requirements


def evaluation_user_requirements(env, model_path, controller,
                                 user_requirements: tuple):
    model = DQN.load(model_path, env=env)
    column_names = ['alpha', 'beta', 'gamma',
                    'power', 'delay', 'throughput',
                    'reward']
    # Test the trained agent for a specific user requirements
    episode_reward = 0
    tsch_schedule = None
    df = None
    episodes = 100
    for i in range(episodes):
        obs, info = env.reset()
        controller.user_requirements = user_requirements
        done = False
        while (not done):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_action, truncated, info = env.step(int(action))
            done = True if done_action or truncated else False
            if reward > episode_reward:
                episode_reward = reward
                # Save the current TSCH schedule in a numpy array
                tsch_schedule = controller.network.tsch_schedule_df(row=False)
                # Save the results in a pandas dataframe
                results = [info['alpha'], info['beta'], info['gamma'],
                           info['power'], info['delay'],
                           info['throughput'], reward]
                df = pd.DataFrame([results], columns=column_names)
    # Print the reward value and the TSCH schedule which is stored in a numpy array
    if tsch_schedule is None:
        print(f"User requirements: {user_requirements}: "
              "no step with a positive reward was found")
        return
    print(f"User requirements: {user_requirements}, reward: {episode_reward}")
    # Print the pandas dataframe
    print(df.to_string())
    # Print TSCH schedule
    controller.network.tsch_print(format_row=False, df=tsch_schedule)
    # Print the TSCH schedule in this format
    # add_link(src=8, dst=6, ch=0, ts=0, controller=controller)
    # loop through the TSCH schedule which is a pandas dataframe
    # tsch_schedule data was added as df.iloc[sch.ch, sch.ts]
    # Now I want to print the string in each iloc[sch.ch, sch.ts]
    show_index = True
    for index, value_list in enumerate(tsch_schedule.values.tolist()):
        row: List[str] = [str(index)] if show_index else []
        row += [str(x) for x in value_list]
        # First element is the time slot
        ts = row[0]
        # row[1] and row[2] are channel 0 and 1
        # if there is a string in the channel, then it is a link
        if row[1] != '':
            # The string is of the form "(src-dst)"
            # We need to remove the parenthesis
            link = row[1].replace('(', '').replace(')', '')
            # Split the string by the dash
            src, dst = link.split('-')
            # src and dst are of the form x.x, we just keep the first number
            src = src.split('.')[0]
            dst = dst.split('.')[0]
            # Print the link
            print(
                f"add_link(src={src}, dst={dst}, ch={0}, ts={ts}, controller=controller)")
        if row[2] != '':
            # The string is of the form "(src-dst)"
            # We need to remove the parenthesis
            link = row[2].replace('(', '').replace(')', '')
            # Split the string by the dash
            src, dst = link.split('-')
            # src and dst are of the form x.x, we just keep the first number
            src = src.split('.')[0]
            dst = dst.split('.')[0]
            # Print the link
            print(
                f"add_link(src={src}, dst={dst}, ch={1}, ts={ts}, controller=controller)")


def evaluation_all_user_requirements(env, model_path, controller):
    # Array of tuples that contains the user requirements
    user_requirements = [(0.4, 0.4, 0.2), (0.2, 0.4, 0.4), (0.4, 0.2, 0.4)]
    for user_requirement in user_requirements:
        evaluation_user_requirements(env=env, model_path=model_path,
                                     controller=controller,
                                     user_requirements=user_requirement)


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
    # Overwrite the contiki source in the config file
    if argparse.contiki:
        config.contiki.source = os.path.abspath(argparse.contiki)
        config.docker.contiki = config.contiki.source
    # Overwrite the run in cooja in the config file
    # By default all environments run in Cooja
    if argparse.cooja is False:
        config.reinforcement_learning.run_in_cooja = argparse.cooja
    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)
    # ----------------- RL environment ----------------------------
    train_env = controller.reinforcement_learning.env
    train_env = Monitor(train_env, monitor_log_dir)
    # Train the agent
    best_model = SaveOnBestTrainingRewardCallback(
        check_freq=100, log_dir=monitor_log_dir)
    if argparse.train:
        train(train_env, tensorlog=log_dir,
              callback=best_model,
              monitor_log_dir=monitor_log_dir,
              model_path=argparse.model,
              controller=controller,
              type_of_env=argparse.env)
    else:
        evaluation_all_user_requirements(env=train_env, model_path=argparse.model,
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
    parser.add_argument('--env', '--action', choices=[
                        'add', 'remove', "high_level"], help='Specify the type of environment')
    args = parser.parse_args()
    main(argparse=args)
    sys.exit(0)

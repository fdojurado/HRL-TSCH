# This scriot is used to automate the results of the experiments.
# It runs the simulation for each of the experiments and saves the results in a csv file in the results folder.
# Each experiment is a tuple of weights of user requirements.
# The user requirements weights are:
# Power consumption, latency, and throughput.
# The weights are a number between 0 and 1.
# Each weight has a step of 0.1.
# The sum of the weights is 1.
# alpha represents the weight of the power consumption.
# beta represents the weight of the latency.
# gamma represents the weight of the throughput.

import os
import pandas as pd
import argparse
import sys
import logging
from rich.logging import RichHandler
from sdwsn_controller.config import SDWSNControllerConfig, CONTROLLERS
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import DQN
from sdwsn_controller.reinforcement_learning.hrl import common
from sdwsn_controller.node.node import Node

from sdwsn_controller.tsch.schedule import cell_type

SELF_PATH = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.normpath(
    os.path.join(SELF_PATH, "automated_results.json"))


def generate_user_requirements():
    user_requirements = []
    for alpha in range(0, 11):
        for beta in range(0, 11):
            for gamma in range(0, 11):
                if alpha + beta + gamma == 10:
                    user_requirements.append(
                        (alpha / 10, beta / 10, gamma / 10))
    return user_requirements


def evaluate_user_requirement(env, model_path,
                              controller, user_requirement):
    # print(f"Generating TSCH schedule for user requirement: {user_requirement}")
    # Load the model
    model = DQN.load(
        model_path, env=env)
    episode_reward = 0
    episodes = 1500
    tsch_schedule = None
    for i in range(episodes):
        obs, info = env.reset()
        controller.user_requirements = user_requirement
        done = False
        while (not done):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_action, truncated, info = env.step(int(action))
            done = True if done_action or truncated else False
            if reward > episode_reward:
                episode_reward = reward
                # Save the current TSCH schedule in a numpy array
                tsch_schedule = controller.network.tsch_schedule_df(row=False)
    # controller.stop()
    return tsch_schedule


def convert_schedule_to_dict(tsch_schedule):
    tsch_schedule_dict = {}
    for index_row, row in tsch_schedule.iterrows():
        row_dict = {}
        for index_column, column in enumerate(row):
            if column != '':
                time_range = column.strip('()').split('-')
                time_range = tuple(map(float, time_range))
                row_dict[index_column] = time_range if len(
                    time_range) > 1 else ''
        tsch_schedule_dict[index_row] = row_dict
    return tsch_schedule_dict


def main(args):
    # -------------------- Create logger --------------------
    logger = logging.getLogger('main')

    formatter = logging.Formatter(
        '%(asctime)s - %(message)s')
    logger.setLevel(logging.DEBUG)

    stream_handler = RichHandler(rich_tracebacks=True)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)

    log_dir = os.path.normpath(os.path.join(SELF_PATH, "trained_model"))
    os.makedirs(log_dir, exist_ok=True)

    # Create the folder of the output if it does not exist
    os.makedirs(args.output, exist_ok=True)

    config = SDWSNControllerConfig.from_json_file(args.config)
    if args.contiki:
        config.contiki.source = args.contiki
    if not args.cooja:
        config.reinforcement_learning.run_in_cooja = args.cooja

    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)

    env = controller.reinforcement_learning.env
    env = Monitor(env, log_dir)

    user_requirements = generate_user_requirements()

    results_tsch_schedules = {}

    # Lets loop only for the first 2 user requirements
    # user_requirements = user_requirements[:2]

    for user_requirement in user_requirements:
        tsch_schedule = evaluate_user_requirement(
            env, args.model, controller, user_requirement)
        tsch_schedule_dict = convert_schedule_to_dict(tsch_schedule)
        results_tsch_schedules[user_requirement] = {'ts': tsch_schedule_dict}

    # print(f"Results: {results_tsch_schedules}")
    # Stop the controller
    controller.stop()

    # Convert each TSCH schedule to a pandas dataframe
    for user_requirement in results_tsch_schedules:
        tsch_schedule = results_tsch_schedules[user_requirement]['ts']
        # Convert to dataframe
        df = pd.DataFrame.from_dict(tsch_schedule, orient='index')
        # Save the dataframe to a csv file
        df.to_csv(os.path.join(args.output, f"ts_{user_requirement}.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default=CONFIG_FILE, help="Path to the config file.")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to the model.")
    parser.add_argument('--cooja', action='store_true', help='Run in Cooja')
    parser.add_argument("--contiki", type=str, default=None,
                        help="Path to the Contiki-NG source folder.")
    parser.add_argument("--output", type=str, default="./results",
                        help="Path to the output folder.")
    args = parser.parse_args()
    main(args)
    sys.exit(0)

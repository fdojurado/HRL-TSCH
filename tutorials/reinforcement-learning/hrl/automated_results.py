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
    episodes = 1000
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


def add_link(src, dst, ch, ts, controller):
    src = controller.network.nodes_get(src)
    src.tsch_add_link(
        cell_type.UC_TX, ch=ch, ts=ts, dst=dst)
    dst = controller.network.nodes_get(dst)
    dst.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts, dst=src.id)


def run_simulation(args, log_dir, config,
                   user_requirements, tsch_schedule, output_folder=None):
    if args.contiki:
        config.contiki.source = args.contiki
    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)
    env = controller.reinforcement_learning.env
    env = Monitor(env, log_dir)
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
    # User requirements is the first element of tsch_schedule dictionary
    # print(f"Running simulation for user requirement: {user_requirements}")
    controller.network.tsch_clear()
    controller.network.tsch_slotframe_size = 17
    # Now we add the TSCH schedule to the network
    # Lets loop through the TSCH schedule timeslots which are
    # the values of the tsch_schedule dictionary
    for timeslots_dict in tsch_schedule.values():
        # print(f"Adding timeslots dict: {timeslots_dict}")
        # Only loop through the timeslots dictionary if it is not empty
        if timeslots_dict != {}:
            # Lets loop through the TSCH schedule ts
            for ts, link in timeslots_dict.items():
                # print(f"Adding ts: {ts}")
                # print(f"Adding link: {link}")
                if ts != {}:
                    # loop through channels
                    for channel, link in link.items():
                        if link != {}:
                            link = tuple(map(int, link))
                            source = link[0]
                            destination = link[1]
                            add_link(source, destination, channel,
                                     ts, controller)
    # controller.network.tsch_print(format_row=False)
    # Send the entire routes
    controller.send_routes()
    controller.send_tsch_schedules()
    controller.wait()
    # We stop the controller when the simulation triggered the timeout
    # The file is located in the script folder + simulation_script
    # The file is called COOJA.log
    # Lets open the file and read the last line
    cooja_log = os.path.normpath(
        os.path.join(config.contiki.source, config.contiki.script_folder, 'COOJA.log'))
    # print(f"Cooja log: {cooja_log}")
    while True:
        # The simulation is completed when we read "TEST OK"
        try:
            with open(cooja_log, "r") as f:
                contents = f.read()
                if "TEST OK" in contents:
                    break
        except FileNotFoundError:
            pass
        except PermissionError as ex:
            print(f"Cannot read Cooja log: {ex}")
            return False
    print(f"Simulation completed for user requirement: {user_requirements}")
    # Now that the simulation is completed, we can read the results
    # The results are in the COOJA.testlog file
    cooja_testlog = os.path.normpath(
        os.path.join(config.contiki.source, config.contiki.script_folder, 'COOJA.testlog'))
    # print(f"Cooja testlog: {cooja_testlog}")
    # Lets open the file and get the contents
    with open(cooja_testlog, "r") as f:
        cooja_testlog_contents = f.read()
    # Save the coojalog contents in a csv file
    # The csv file is located in the output folder
    # The csv file is called user_requirement.csv
    # write the contents of the cooja_testlog_contents to the csv file
    if output_folder:
        csv_file = os.path.normpath(os.path.join(
            output_folder, f"{user_requirements}.csv"))
        with open(csv_file, "w") as f:
            f.write(cooja_testlog_contents)
    # Stop the controller
    controller.stop()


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

    # Loop through the results dictionary
    for user_requirement, tsch_schedule in results_tsch_schedules.items():
        # print(f"Running simulation for TSCH schedule: {user_requirement}")
        run_simulation(args, log_dir, config, user_requirement, tsch_schedule,
                       output_folder=args.output)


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

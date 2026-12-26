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
import re

from sdwsn_controller.tsch.schedule import cell_type

SELF_PATH = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.normpath(
    os.path.join(SELF_PATH, "automated_results.json"))


def custom_split(input_str):
    # Use regular expression to split the string based on the pattern
    parts = re.findall(r'\d+|"(?:[^"]|(?<=\\)")*"|(?<=,)(?=,)', input_str)

    # Remove extra quotes and spaces
    parts = [re.sub(r'^"|"$', '', part) for part in parts]

    return parts


def load_tsch_schedule(file_path):
    # The format of the file is:
    # timeslot, channel0, channel1, etc.
    # The first line is the header.
    with open(file_path, "r") as f:
        lines = f.readlines()
        tsch_schedule = {}
        for line in lines[1:]:
            # print(line)
            line_comma = line.strip().split(",")
            # Remove the first element of the line, which is the timeslot
            ts_number = line_comma[0]
            timeslot_dict = {}
            # print(f"Timeslot: {ts_number}")
            # Split by comma only if they are outside of the parenthesis
            channels = custom_split(line)
            # print(f"Channels: {channels}")
            # Remove the first element of the list, which is the timeslot
            channels = channels[1:]
            # Enumerate the channels but dont consider the  ',' elements
            for i, link in enumerate(channels):
                if link != "" and link != ",":
                    # Put this string into a tuple
                    link = link.strip('()').split(",")
                    link = tuple(map(float, link))
                    timeslot_dict[i] = link
            tsch_schedule[ts_number] = timeslot_dict
            # print(f"Timeslot dict: {timeslot_dict}")
        return tsch_schedule


def add_link(src, dst, ch, ts, controller):
    src = controller.network.nodes_get(src)
    src.tsch_add_link(
        cell_type.UC_TX, ch=ch, ts=ts, dst=dst)
    dst = controller.network.nodes_get(dst)
    dst.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts, dst=src.id)


def run_simulation(args, log_dir, config,
                   user_requirements, tsch_schedule, output_folder=None):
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
    for ts, links in tsch_schedule.items():
        ts = int(ts)
        # loop through the channels dictionary
        for channel, link in links.items():
            if link != {}:
                link = tuple(map(int, link))
                source = link[0]
                destination = link[1]
                add_link(source, destination, channel,
                         ts, controller)
    # Set the slotframe size if provided
    if args.slotframe:
        controller.network.tsch_slotframe_size = args.slotframe
    controller.network.tsch_print(format_row=False)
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
        config.contiki.source = os.path.abspath(args.contiki)
        config.docker.contiki = config.contiki.source
    if not args.cooja:
        config.reinforcement_learning.run_in_cooja = args.cooja
    if args.orchestra:
        config.contiki.simulation_script = "cooja-elise-rl-tsch-orchestra.csc"
        config.docker.simulation_script = config.contiki.simulation_script

    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)

    env = controller.reinforcement_learning.env
    env = Monitor(env, log_dir)

    results_tsch_schedules = {}

    # From the TSCH schedules folder, we get the TSCH schedules
    # Lets loop through the TSCH schedules files which are
    # the files in the TSCH schedules folder
    for tsch_schedule_file in os.listdir(args.tsch_schedules_folder):
        # Skip the files that are not csv files
        if not tsch_schedule_file.endswith(".csv"):
            continue
        # print(f"TSCH schedule file: {tsch_schedule_file}")
        # Lets load the csv files into a dictionary
        # The dictionary key is the user requirement
        # The dictionary value is the TSCH schedule
        tsch_schedule = load_tsch_schedule(
            os.path.join(args.tsch_schedules_folder, tsch_schedule_file))
        # print(f"TSCH schedule: {tsch_schedule}")
        user_requirement = tsch_schedule_file.split(".csv")[0]
        # Get what is inside the parenthesis
        user_requirement = user_requirement.split("(")[1]
        user_requirement = "(" + user_requirement
        results_tsch_schedules[user_requirement] = tsch_schedule
    # print(f"Results TSCH schedules: {results_tsch_schedules}")
    # Loop through the results dictionary
    for user_requirement, tsch_schedule in results_tsch_schedules.items():
        print(f"Running simulation for TSCH schedule: {user_requirement}")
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
    parser.add_argument("--tsch_schedules_folder", type=str, default=None,
                        help="Path to the TSCH schedules folder.")
    parser.add_argument("--output", type=str, default="./results",
                        help="Path to the output folder.")
    parser.add_argument("-sf", "--slotframe", type=int, default=None,
                        help="Slotframe size.")
    parser.add_argument("-orch", "--orchestra", action='store_true',
                        help="Run the orchestra experiment.")
    args = parser.parse_args()
    main(args)
    sys.exit(0)

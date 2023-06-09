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

from datetime import datetime

from sdwsn_controller.common import common
from sdwsn_controller.reinforcement_learning.reward_processing import \
    RewardProcessing
from sdwsn_controller.tsch.schedule import cell_type
from rich.table import Table
import numpy as np
import logging

# Constants for packet delay calculation
SLOT_DURATION = 10

logger = logging.getLogger(f'main.{__name__}')


class HierarchicalRLRewardProcessing(RewardProcessing):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        self.__name = "Hierarchical RL Reward Processing"
        self.__network = kwargs.get("network")

        super().__init__()

    @property
    def name(self):
        return self.__name

    def calculate_reward(self, alpha, beta, delta, _) -> dict:
        # Print alpha, beta and delta
        # print(f"Alpha: {alpha}, Beta: {beta}, Delta: {delta}")
        sample_time = datetime.now().timestamp() * 1000.0
        # Get the network delay
        network_delay = self.__get_network_delay()
        # print(f"Network delay: {network_delay}")
        # Normalize the network delay
        normalized_network_delay = network_delay / 100
        # print(f"Normalized network delay: {normalized_network_delay}")
        # Assert that the normalized network delay is between 0 and 1
        assert normalized_network_delay >= 0 and \
            normalized_network_delay <= 1
        # Get the network energy
        network_energy = self.__get_network_energy()
        # print(f"Network energy: {network_energy}")
        # Normalize the network energy
        normalized_network_energy = network_energy / 100
        # print(f"Normalized network energy: {normalized_network_energy}")
        # Assert that the normalized network energy is between 0 and 1
        assert normalized_network_energy >= 0 and \
            normalized_network_energy <= 1
        # Get the network reliability
        network_reliability = self.__get_network_reliability()
        # print(f"Network reliability: {network_reliability}")
        # Since we want to maximize the network reliability, we
        # Normalize the network reliability
        normalized_network_reliability = network_reliability / 10
        # Define reliability in terms of packet loss rate
        network_reliability = 1 - network_reliability
        # print(
        #     f"Normalized network reliability: {normalized_network_reliability}")
        # Assert that the normalized network reliability is between 0 and 1
        assert normalized_network_reliability >= 0 and \
            normalized_network_reliability <= 1
        # Calculate the reward
        reward = 2-1 * (alpha * normalized_network_delay +
                        beta * normalized_network_energy +
                        delta * normalized_network_reliability)
        # print(f"Reward: {reward}")
        info = {
            "timestamp": sample_time,
            "alpha": alpha,
            "beta": beta,
            "delta": delta,
            'power': network_energy,
            'power_normalized': normalized_network_energy,
            'delay': network_delay,
            'delay_normalized': network_delay,
            'reliability': network_reliability,
            'reliability_normalized': normalized_network_reliability,
            'current_sf_len': self.__network.tsch_slotframe_size,
            'last_ts_in_schedule': self.__network.tsch_last_ts(),
            'reward': reward
        }
        return info

    def __get_network_delay(self):
        # Get the delay for each node
        delay = {}
        for node in self.__network.nodes.values():
            # print(f"Calculating delay for node {node.id}")
            if node.id != 0 and node.id != 1:
                # Calculate the weighted delay for each node
                weighted_delay = node.delay_probability_distribution(
                    sf_size=self.__network.tsch_slotframe_size)
                # print(f"Weighted delay for node {node.id}: {weighted_delay}")
                # We now calculate the delay in intermediate nodes to the sink
                # We need to get the path from the node to the sink
                sink = self.__network.nodes_get(0)
                paths = self.__network.routes_get_path(node, sink)
                # The paths are a list of lists of integers
                # Lets convert them to a list of tuples
                path_tuples = [(paths[i], paths[i+1])
                               for i in range(len(paths) - 1)]
                # print(f"Paths: {path_tuples}")
                # Loop through the paths
                intermediate_delays = []
                for path in path_tuples:
                    src = path[0]
                    dst = path[1]
                    closest_tx_slot = []
                    # print(f"Path: {src.id} -> {dst.id}")
                    if dst.id != 0 and dst.id != 1:
                        # print("adding intermediate node delay")
                        # Get the all Tx slots in the source node
                        src_schedule = src.tsch_get()
                        src_schedule_tx = []
                        for schedule in src_schedule.values():
                            if schedule.schedule_type == cell_type.UC_TX:
                                src_schedule_tx.append(schedule.ts)
                        # Get the all Rx slots in the destination node
                        dst_schedule = dst.tsch_get()
                        dst_schedule_tx = []
                        for schedule in dst_schedule.values():
                            if schedule.schedule_type == cell_type.UC_TX:
                                dst_schedule_tx.append(schedule.ts)
                        # print(f"Tx slots: {src_schedule_tx}")
                        # print(f"Rx slots: {dst_schedule_tx}")
                        # For all Tx slots in the source node, find
                        # the closest Tx slot in the destination node
                        # Calculate the delay for each Tx slot in the source node
                        for tx_slot in src_schedule_tx:
                            min_timeslot = 100000
                            for rx_slot in dst_schedule_tx:
                                diff = rx_slot - tx_slot
                                if diff < 0:
                                    diff = diff + \
                                        self.__network.tsch_slotframe_size
                                if diff < min_timeslot:
                                    min_timeslot = diff
                            # print(f"Min timeslot: {min_timeslot}")
                            closest_tx_slot.append(min_timeslot)
                        # print(f"Closest Tx slots: {closest_tx_slot}")
                    # Get the maximum delay in the closest Tx slots if any
                    if len(closest_tx_slot) > 0:
                        max_delay = max(closest_tx_slot)
                        # print(f"Max delay: {max_delay}")
                    else:
                        max_delay = 0
                        # print(f"Max delay: {max_delay}")
                    intermediate_delays.append(max_delay)
                # The delay is the sum of the weighted delay and the overall
                # print(f"Intermediate delays: {intermediate_delays}")
                total_delay = weighted_delay + sum(intermediate_delays)
                # print(f"The total delay for node {node.id} is {total_delay}")
                delay[node.id] = total_delay
        # print(f"Total delays: {delay}")
        # Sum the delays
        delay_sum = sum(delay.values())
        return delay_sum

    def __get_network_energy(self):
        # Get the energy for each node
        energy = {}
        # Weight for Rx energy
        rx_weight = 4
        # Weight for Tx energy
        tx_weight = 1
        for node in self.__network.nodes.values():
            # print(f"Calculating energy for node {node.id}")
            if node.id != 0 and node.id != 1:
                # Get the number of Tx and RX slots
                tx_slots = 0
                rx_slots = 0
                for schedule in node.tsch_get().values():
                    if schedule.schedule_type == cell_type.UC_TX:
                        tx_slots += 1
                    elif schedule.schedule_type == cell_type.UC_RX:
                        rx_slots += 1
                # print(f"Tx slots: {tx_slots}")
                # print(f"Rx slots: {rx_slots}")
                # Calculate Rx energy contribution
                rx_energy = rx_slots * rx_weight
                # print(f"Rx energy: {rx_energy}")
                # Calculate Tx energy contribution
                tx_energy = tx_slots * tx_weight
                # print(f"Tx energy: {tx_energy}")
                # Calculate the total energy
                total_energy = rx_energy + tx_energy
                # print(f"Total energy: {total_energy}")
                energy[node.id] = total_energy
        # print(f"Total energy: {energy}")
        # Sum the energy
        energy_sum = sum(energy.values())
        return energy_sum

    def __get_network_reliability(self):
        # Get the reliability for each node
        reliability = {}
        for node in self.__network.nodes.values():
            # print(f"Calculating reliability for node {node.id}")
            if node.id != 0 and node.id != 1:
                # Reliability is simply calculated as the ratio of
                # the number of Tx slots to slotframe size
                tx_slots = 0
                for schedule in node.tsch_get().values():
                    if schedule.schedule_type == cell_type.UC_TX:
                        tx_slots += 1
                # print(f"Tx slots: {tx_slots}")
                # print(f"Slotframe size: {self.__network.tsch_slotframe_size}")
                reliability[node.id] = tx_slots / \
                    self.__network.tsch_slotframe_size
        # print(f"Total reliability: {reliability}")
        # Sum the reliability
        reliability_sum = sum(reliability.values())
        return reliability_sum

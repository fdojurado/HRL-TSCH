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
from sdwsn_controller.node.node import Node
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
        # Define reliability in terms of packet loss rate
        network_reliability = 1 - network_reliability
        # print(f"Network pkt loss rate: {network_reliability}")
        # Normalize the network reliability
        normalized_network_reliability = network_reliability / 10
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
            'delay_normalized': normalized_network_delay,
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
                # if the sink is not a direct link, calculate the delay
                intermediate_delay = self.__get_network_intermediate_delay(
                    node, sink)
                # print("intermediate delay is ", intermediate_delay)
                delay[node.id] = weighted_delay + intermediate_delay
                # print(f"Delay for node {node.id}: {delay[node.id]}")
        # Sum the delay
        delay_sum = sum(delay.values())
        # print(f"Total delay: {delay_sum}")
        return delay_sum

    def __get_network_intermediate_delay(self, src: Node, dst: Node):
        # print(
        #     f"Getting the longest intermediate delay path from {src.id} to {dst.id}")
        # Lets get all possible longest paths from the source to the sink.
        # From all starting Tx slots in the source node.
        # Get the all Tx slots in the source node
        src_schedule_tx = src.tsch_get_all_tx()
        # Print all possible starting Tx slots
        # print(f"All possible starting Tx slots: {src_schedule_tx}")
        # For each starting Tx slot, get the longest path to the sink
        intermediate_delays = {}
        for tx_slot in src_schedule_tx:
            # print(f"Starting Tx slot: {tx_slot.ts}")
            # Calculate the longest path from the source to the sink
            delay_path = self.__network.tsch_delay_path(
                src=src, dst=dst, root_ts=tx_slot.ts)
            # print(f"Delay path: {delay_path}")
            intermediate_delays[tx_slot.ts] = delay_path
        # print(f"Intermediate delays: {intermediate_delays}")
        return max(intermediate_delays.values())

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
                # print(f"Calculating energy for node {node.id}")
                # Get the number of Tx and RX slots
                tx_slots = node.tsch_get_num_tx()
                rx_slots = node.tsch_get_num_rx()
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
                tx_slots = node.tsch_get_num_tx()
                # print(f"Tx slots: {tx_slots}")
                # print(f"Slotframe size: {self.__network.tsch_slotframe_size}")
                reliability[node.id] = tx_slots / \
                    self.__network.tsch_slotframe_size
                # print(f"Reliability of node {node.id}: {reliability[node.id]}")
        # print(f"Total reliability: {reliability}")
        # Sum the reliability
        reliability_sum = sum(reliability.values())
        return reliability_sum

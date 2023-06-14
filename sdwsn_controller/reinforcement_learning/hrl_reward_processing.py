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
from sdwsn_controller.reinforcement_learning.reward_processing import \
    get_network_power_consumption, get_network_delay, get_network_pdr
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
        self.__run_in_cooja = config.reinforcement_learning.run_in_cooja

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
        normalized_network_delay = network_delay / 200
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
        # Get the packet loss
        packet_loss = self.__get_network_packet_loss()
        # Normalize the packet loss
        normalized_packet_loss = packet_loss / 10
        # print(
        #     f"Normalized network packet loss: {normalized_packet_loss}")
        # Assert that the normalized network packet loss is between 0 and 1
        assert normalized_packet_loss >= 0 and \
            normalized_packet_loss <= 1
        # Calculate the reward
        reward = 2-1 * (alpha * normalized_network_energy +
                        beta * normalized_network_delay +
                        delta * normalized_packet_loss)
        # Lets attach the real network performance metrics
        # when the network runs in Cooja
        if self.__run_in_cooja:
            _, cooja_network_energy, _ = \
                get_network_power_consumption(network=self.__network)
            _, cooja_network_delay, _ = get_network_delay(
                network=self.__network)
            _, cooja_network_packet_loss = get_network_pdr(
                network=self.__network)
            cooja_network_packet_loss = 1 - cooja_network_packet_loss
        else:
            cooja_network_energy = 0
            cooja_network_delay = 0
            cooja_network_packet_loss = 0

        # print(f"Reward: {reward}")
        info = {
            "timestamp": sample_time,
            "alpha": alpha,
            "beta": beta,
            "gamma": delta,
            'power': network_energy,
            'power_normalized': normalized_network_energy,
            'delay': network_delay,
            'delay_normalized': normalized_network_delay,
            'packet_loss': packet_loss,
            'packet_loss_normalized': normalized_packet_loss,
            'current_sf_len': self.__network.tsch_slotframe_size,
            'last_ts_in_schedule': self.__network.tsch_last_ts(),
            'cooja_power': cooja_network_energy,
            'cooja_delay': cooja_network_delay,
            'cooja_packet_loss': cooja_network_packet_loss,
            'reward': reward
        }
        return info

    def __get_network_delay(self):
        # Weights for importance of each delay contribution
        weights = {
            'generation_delay': 1,
            'intermediate_delay': 1
        }
        # Get the delay for each node
        delay = {}
        for node in self.__network.nodes.values():
            # print(f"Calculating delay for node {node.id}")
            if node.id != 0 and node.id != 1:
                # Calculate the weighted delay for each node
                generation_delay = node.delay_probability_distribution(
                    sf_size=self.__network.tsch_slotframe_size)
                # print(f"Weighted delay for node {node.id}: {generation_delay}")
                # We now calculate the delay in intermediate nodes to the sink
                # We need to get the path from the node to the sink
                sink = self.__network.nodes_get(0)
                # intermediate delay calculation
                intermediate_delay = self.__get_network_intermediate_delay(
                    node, sink)
                # print("intermediate delay is ", intermediate_delay)
                delay[node.id] = weights['generation_delay'] * \
                    generation_delay + weights['intermediate_delay'] * \
                    intermediate_delay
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
        # Weights for importance of each energy contribution
        weights = {
            'rx_weight': 4,
            'tx_weight': 1
        }
        # Get the energy for each node
        energy = {}
        for node in self.__network.nodes.values():
            # print(f"Calculating energy for node {node.id}")
            if node.id != 0 and node.id != 1:
                # print(f"Calculating energy for node {node.id}")
                # Get the number of Tx and RX slots
                tx_slots = node.tsch_get_num_tx()
                rx_slots = node.tsch_get_num_rx()
                # print(f"Tx slots: {tx_slots}")
                # print(f"Rx slots: {rx_slots}")
                energy[node.id] = weights['rx_weight'] * \
                    rx_slots + weights['tx_weight'] * tx_slots
                # print(f"Energy for node {node.id}: {energy[node.id]}")
        # print(f"Total energy: {energy}")
        # Sum the energy
        energy_sum = sum(energy.values())
        return energy_sum

    def __get_network_packet_loss(self):
        # Get the packet loss for each node
        packet_loss = {}
        for node in self.__network.nodes.values():
            # print(f"Calculating packet loss for node {node.id}")
            if node.id != 0 and node.id != 1:
                # Packet loss is simply calculated as the ratio of
                # the number of Tx slots to slotframe size
                tx_slots = node.tsch_get_num_tx()
                # print(f"Tx slots: {tx_slots}")
                # print(f"Slotframe size: {self.__network.tsch_slotframe_size}")
                packet_loss[node.id] = 1 - \
                    (tx_slots / self.__network.tsch_slotframe_size)
                # print(f"Packet loss of node {node.id}: {packet_loss[node.id]}")
        # print(f"Total packet loss: {packet_loss}")
        # Sum the packet loss
        packet_loss_sum = sum(packet_loss.values())
        return packet_loss_sum

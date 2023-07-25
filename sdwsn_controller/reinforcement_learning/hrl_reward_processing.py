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
        self.__run_in_cooja = config.reinforcement_learning.run_in_cooja
        self.__slot_duration = config.tsch.slot_duration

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
        normalized_network_delay = network_delay / 1000
        # print(f"Normalized network delay: {normalized_network_delay}")
        # Assert that the normalized network delay is between 0 and 1
        assert normalized_network_delay >= 0 and \
            normalized_network_delay <= 1
        # Get the network power
        network_power = self.__get_network_power()
        # print(f"Network power: {network_power}")
        # Normalize the network power
        normalized_network_power = network_power / 4000
        # print(f"Normalized network power: {normalized_network_power}")
        # Assert that the normalized network power is between 0 and 1
        assert normalized_network_power >= 0 and \
            normalized_network_power <= 1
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
        reward = 2-1 * (alpha * normalized_network_power +
                        beta * normalized_network_delay +
                        delta * normalized_packet_loss)
        # Lets attach the real network performance metrics
        # when the network runs in Cooja
        if self.__run_in_cooja:
            cooja_network_power = \
                cooja_get_network_power(network=self.__network)
            cooja_network_delay = cooja_get_network_delay(
                network=self.__network)
            cooja_network_packet_loss = cooja_get_network_packet_loss(
                network=self.__network)
        else:
            cooja_network_power = 0
            cooja_network_delay = 0
            cooja_network_packet_loss = 0

        # print(f"Reward: {reward}")
        info = {
            "timestamp": sample_time,
            "alpha": alpha,
            "beta": beta,
            "gamma": delta,
            'power': network_power,
            'power_normalized': normalized_network_power,
            'delay': network_delay,
            'delay_normalized': normalized_network_delay,
            'packet_loss': packet_loss,
            'packet_loss_normalized': normalized_packet_loss,
            'current_sf_len': self.__network.tsch_slotframe_size,
            'last_ts_in_schedule': self.__network.tsch_last_ts(),
            'cooja_power': cooja_network_power,
            'cooja_delay': cooja_network_delay,
            'cooja_packet_loss': cooja_network_packet_loss,
            'rx': self.__network.tsch_num_rx_slots(),
            'tx': self.__network.tsch_num_tx_slots(),
            'reward': reward
        }
        return info

    def __get_network_delay(self):
        # Get the delay for each node
        delay = {}
        for node in self.__network.nodes.values():
            if node.id > 1:
                # print(f"Calculating delay for node {node.id}")
                # Calculate the weighted delay for each node
                # print(f"Weighted delay for node {node.id}: {generation_delay}")
                # We now calculate the delay in intermediate nodes to the sink
                # We need to get the path from the node to the sink
                sink = self.__network.nodes_get(0)
                # intermediate delay calculation
                intermediate_delay = self.__get_network_intermediate_delay(
                    node, sink)
                # print("intermediate delay is ", intermediate_delay)
                delay[node.id] = intermediate_delay
                # print(f"Delay for node {node.id}: {delay[node.id]}")
        # print(f"Total delay: {delay}")
        # Average the delay
        delay_avg = sum(delay.values()) / len(delay)
        # print(f"Total delay: {delay_sum}")
        return delay_avg

    def __get_network_intermediate_delay(self, src: Node, dst: Node):
        # print(
        #     f"Getting the longest worst-case delay from {src.id} to {dst.id}")
        # Noise standard deviation
        noise_std = 2
        worst_case_delays = {}
        # Calculate the probability of congestion for each node in the path
        # Routing paths
        paths = self.__network.routes_get_path(src, dst)
        routing_tuples = [(paths[i], paths[i+1])
                          for i in range(len(paths) - 1)]
        # Noise scale factor
        noise_scale_factor = noise_std * len(routing_tuples)
        # print(f"Noise scale factor: {noise_scale_factor}")
        # Confestion probabilities
        congestion_probabilities = \
            self.__network.nodes_congestion_probability()
        # Add the congestion probability of the sink
        sink = self.__network.nodes_get(1)
        congestion_probabilities[sink.id] = \
            self.__network.nodes_congestion_sink(
            node=routing_tuples[-1][0])
        # print(f"Congestion probabilities: {congestion_probabilities}")
        path_congestion_probabilities = {}
        for link in routing_tuples:
            destination = link[1]
            if destination.id > 0:
                if destination.id == dst.id:
                    path_congestion_probabilities[destination.id] = 0
                    continue
                path_congestion_probabilities[destination.id] = \
                    congestion_probabilities[destination.id]
        # print(
        #     f"Path congestion probabilities: {path_congestion_probabilities}")
        max_congestion_probability = sum(
            path_congestion_probabilities.values())
        # print(
        #     f"Sum congestion probability: {max_congestion_probability}")
        # For all time slots in the slotframe, get the longest path
        # from the source to the sink
        for ts in range(self.__network.tsch_slotframe_size):
            # Get the number of timeslots from the current timeslot to the
            # end of the scheduled transmission
            # print(f"Current timeslot: {ts}")
            # Get the number of timeslots from the current timeslot to the
            # end of the scheduled transmission
            num_slots, slot = src.tsch_timeslots_to_next_transmission(
                current_ts=ts,
                sf_size=self.__network.tsch_slotframe_size)
            # print(f"Number of slots: {num_slots}, slot: {slot}")
            delay_path = self.__network.tsch_delay_path(
                src=src, dst=dst, root_ts=slot)
            # print(f"Delay path: {delay_path}")
            worst_case_delays[ts] = (num_slots + delay_path) * \
                self.__slot_duration + 2*self.__slot_duration
            # print(f"Worst case delay: {worst_case_delays[ts]}")
        # print(f"Worst case delays: {worst_case_delays}")
        max_worst_case_delay = max(worst_case_delays.values())
        # print(f"Max worst case delay: {max_worst_case_delay}")
        delay = max_worst_case_delay + \
            max_congestion_probability * self.__network.tsch_slotframe_size * \
            self.__slot_duration + np.random.normal(0, noise_scale_factor)
        # print(f"Delay: {delay}")
        return delay

    def __get_network_power(self):
        # Noise standard deviation
        sigma = 1.8
        power_off = 540.5
        # Weights for importance of each power contribution
        weights = {
            'rx_weight': 289.5,
            'tx_weight': 3.5
        }
        # Get the power for each node
        power = {}
        for node in self.__network.nodes.values():
            if node.id > 1:
                num_rx_slots = node.tsch_get_num_rx()
                num_tx_slots = node.tsch_get_num_tx()
                power_val = power_off + weights['rx_weight'] * num_rx_slots + \
                    weights['tx_weight'] * num_tx_slots
                # noise scale factor
                noise_scale_factor_rx = num_rx_slots * sigma * 1.1
                noise_scale_factor_tx = num_tx_slots * sigma
                # Calculate the noise
                noise_rx = np.random.normal(0, noise_scale_factor_rx)
                noise_tx = np.random.normal(0, noise_scale_factor_tx)
                # Add the noise to the power
                power_val += noise_rx + noise_tx
                power[node.id] = power_val
                print(f"Power for node {node.id}: {power[node.id]}")
        # print(f"Total power: {power}")
        # Calculate the average power
        power_avg = sum(power.values()) / len(power)
        return power_avg

    def __get_network_packet_loss(self):
        # Get the packet loss for each node
        packet_loss = {}
        for node in self.__network.nodes.values():
            # print(f"Calculating packet loss for node {node.id}")
            if node.id > 1:
                # Packet loss is simply calculated as the ratio of
                # the number of Tx slots to slotframe size
                tx_slots = node.tsch_get_num_tx()
                # print(f"Tx slots: {tx_slots}")
                # print(f"Slotframe size: {self.__network.tsch_slotframe_size}")
                packet_loss[node.id] = 1 - \
                    (np.log(tx_slots) / self.__network.tsch_slotframe_size)
                # print(f"Packet loss of node {node.id}: {packet_loss[node.id]}")
        # print(f"Total packet loss: {packet_loss}")
        # Calculate the average packet loss
        packet_loss_avg = sum(packet_loss.values()) / len(packet_loss)
        return packet_loss_avg

# All methods related to cooja performance metrics


def cooja_get_network_delay(network):
    # Get the delay for each node
    delay = {}
    for node in network.nodes.values():
        if node.id > 1:
            # node.delay_print()
            delay[node.id] = node.delay_get_worst_case()
    # Print average delay
    # print(f"Cooja delay samples: {delay}")
    # Calculate the average delay
    delay_avg = sum(delay.values()) / len(delay)
    # print(f"Total delay avg: {delay_avg}")
    return delay_avg


def cooja_get_network_power(network):
    # Get the power for each node
    power = {}
    for node in network.nodes.values():
        if node.id > 1:
            power[node.id] = node.energy_get_last()
    # Print the power
    # print(f"Cooja power samples: {power}")
    # Calculate the average power
    power_avg = sum(power.values()) / len(power)
    return power_avg


def cooja_get_network_packet_loss(network):
    # Get the packet loss for each node
    packet_loss = {}
    for node in network.nodes.values():
        if node.id > 1:
            packet_loss[node.id] = 1-node.pdr_get_average()
    # Print the packet loss
    # print(f"Cooja packet loss samples: {packet_loss}")
    # Calculate the average packet loss
    packet_loss_avg = sum(packet_loss.values()) / len(packet_loss)
    return packet_loss_avg

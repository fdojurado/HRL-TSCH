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


class Throughput():
    def __init__(
            self,
            data_pkts_per_second: float = 0,
            na_pkts_per_second: float = 0,

    ) -> None:
        self.__data_pkts_throughput = 0
        self.__na_pkts_throughput = 0
        self.__max_tx_throughput_capacity = 0
        # Rx throughput - Children throughput
        self.rx_na_throughput = {}
        self.rx_data_throughput = {}
        self.rx_na_throughput_for_queueing = {}
        self.rx_data_throughput_for_queueing = {}
        # Dictionary to store the maximum throughput capacity of each child
        # The key is the node id and the value is the maximum throughput
        self.max_rx_throughput_capacity_per_child = {}
        self.data_pkts_per_second = data_pkts_per_second
        self.na_pkts_per_second = na_pkts_per_second
        self.total_pkts_per_second = data_pkts_per_second + na_pkts_per_second

    @property
    def max_tx_throughput_capacity(self):
        return self.__max_tx_throughput_capacity

    @max_tx_throughput_capacity.setter
    def max_tx_throughput_capacity(self, value):
        self.__max_tx_throughput_capacity = value

    @property
    def data_pkts_throughput(self):
        return self.__data_pkts_throughput

    @data_pkts_throughput.setter
    def data_pkts_throughput(self, value):
        self.__data_pkts_throughput = value

    @property
    def na_pkts_throughput(self):
        return self.__na_pkts_throughput

    @na_pkts_throughput.setter
    def na_pkts_throughput(self, value):
        self.__na_pkts_throughput = value

    def overall_rx_data_pkts_throughput(self):
        return sum(self.rx_data_throughput.values())

    def overall_data_pkts_throughput(self):
        # Sum all data and NA packets throughput from children
        return self.data_pkts_throughput + \
            self.overall_rx_data_pkts_throughput()

    def overall_rx_na_pkts_throughput(self):
        return sum(self.rx_na_throughput.values())

    def overall_na_pkts_throughput(self):
        return self.na_pkts_throughput + self.overall_rx_na_pkts_throughput()

    def total_rx_throughput_per_child(self):
        throughput_per_child = {}
        for child in self.rx_data_throughput:
            throughput_per_child[child] = self.rx_data_throughput[child] + \
                self.rx_na_throughput[child]
        return throughput_per_child

    def overall_pkts_throughput(self):
        overall_throughput = self.overall_data_pkts_throughput() + \
            self.overall_na_pkts_throughput()
        if overall_throughput > self.max_tx_throughput_capacity:
            throughput_per_child = (self.max_tx_throughput_capacity-(self.data_pkts_throughput+self.na_pkts_throughput)) / \
                len(self.rx_data_throughput)
            # How much data and NA packets throughput per child
            data_throughput_per_child = throughput_per_child * \
                (self.data_pkts_per_second / self.total_pkts_per_second)
            na_throughput_per_child = throughput_per_child * \
                (self.na_pkts_per_second / self.total_pkts_per_second)
            # Update the data and NA packets throughput per child
            for child in self.rx_data_throughput:
                self.rx_data_throughput[child] = data_throughput_per_child
                self.rx_na_throughput[child] = na_throughput_per_child
            return self.max_tx_throughput_capacity
        else:
            return overall_throughput

    def __str__(self) -> str:
        return f"Data throughput: {self.data_pkts_throughput}, " \
            f"NA throughput: {self.na_pkts_throughput}, " \
            f"Max Tx throughput capacity: {self.max_tx_throughput_capacity}, " \
            f"Rx data throughput: {self.rx_data_throughput}, " \
            f"Rx NA throughput: {self.rx_na_throughput}, " \
            f"Max Rx throughput capacity per child: {self.max_rx_throughput_capacity_per_child}, " \
            f"Total Rx throughput per child: {self.total_rx_throughput_per_child()}, " \
            f"Overall data throughput: {self.overall_data_pkts_throughput()}, " \
            f"Overall NA throughput: {self.overall_na_pkts_throughput()}, " \
            f"Overall throughput: {self.overall_pkts_throughput()}"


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

    def calculate_reward(self, alpha, beta, gamma, _) -> dict:
        # Print alpha, beta and gamma
        # print(f"Alpha: {alpha}, Beta: {beta}, Delta: {gamma}")
        sample_time = datetime.now().timestamp() * 1000.0
        # Get the network throughput
        network_throughput, network_throughput_avg = self.__get_network_throughput()
        # print(f"Network throughput: {network_throughput}")
        # print(f"Network throughput avg: {network_throughput_avg}")
        # Normalize the network throughput
        normalized_network_throughput = network_throughput_avg / 20
        # print(
        #     f"Normalized network throughput: {normalized_network_throughput}")
        # Assert that the normalized network throughput is between 0 and 1
        assert normalized_network_throughput >= 0 and \
            normalized_network_throughput <= 1
        # Get the network power
        network_power = self.__get_network_power(network_throughput)
        # print(f"Network power: {network_power}")
        # Normalize the network power
        normalized_network_power = network_power / 50e3
        # print(f"Normalized network power: {normalized_network_power}")
        # Assert that the normalized network power is between 0 and 1
        assert normalized_network_power >= 0 and \
            normalized_network_power <= 1
        # Get the network delay
        network_delay = self.__get_network_delay(network_throughput)
        # print(f"Network delay: {network_delay}")
        # Normalize the network delay
        normalized_network_delay = network_delay / 20000
        # print(f"Normalized network delay: {normalized_network_delay}")
        # Assert that the normalized network delay is between 0 and 1
        assert normalized_network_delay >= 0 and \
            normalized_network_delay <= 1
        # Get the packet loss
        # packet_loss = self.__get_network_packet_loss()
        # Normalize the packet loss
        # normalized_packet_loss = packet_loss / 10
        # print(
        #     f"Normalized network packet loss: {normalized_packet_loss}")
        # Assert that the normalized network packet loss is between 0 and 1
        # assert normalized_packet_loss >= 0 and \
        #     normalized_packet_loss <= 1
        # Calculate the reward
        reward = 2-1 * (alpha * normalized_network_power +
                        beta * normalized_network_delay +
                        gamma * (1 - normalized_network_throughput))
        # print(f"Reward: {reward}")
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
            "gamma": gamma,
            "throughput": network_throughput_avg,
            "throughput_normalized": normalized_network_throughput,
            'power': network_power,
            'power_normalized': normalized_network_power,
            'delay': network_delay,
            'delay_normalized': normalized_network_delay,
            # 'packet_loss': packet_loss,
            # 'packet_loss_normalized': normalized_packet_loss,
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

    def __get_network_delay(self, network_throughput: dict):
        # Calculate the queueing delay for each node
        queueing_delay = {}
        nodes_traffic_load = {}
        for node in self.__network.nodes.values():
            if node.id > 0:
                # print(f"Calculating queueing delay for node {node.id}")
                # Ge the incoming throughput of the node
                arrival_rate = sum(network_throughput[node.id].rx_data_throughput_for_queueing.values()) + \
                    sum(network_throughput[node.id].rx_na_throughput_for_queueing.values(
                    )) + network_throughput[node.id].data_pkts_throughput + network_throughput[node.id].na_pkts_throughput
                # print(f"Arrival rate: {arrival_rate}")
                # Get the service rate of the node
                service_rate = network_throughput[node.id].max_tx_throughput_capacity
                # print(f"Service rate: {service_rate}")
                # Calculate the queueing delay
                node_queueing_delay = arrival_rate / \
                    (service_rate * (service_rate - arrival_rate))
                # Traffic load
                traffic_load = arrival_rate / service_rate
                nodes_traffic_load[node.id] = traffic_load
                if traffic_load > 0.6:
                    node_queueing_delay = 10e3
                else:
                    # Queueing delay is in milliseconds
                    node_queueing_delay = node_queueing_delay * 1000
                queueing_delay[node.id] = node_queueing_delay
                # print(
                #     f"Queueing delay for node {node.id}: {queueing_delay[node.id]}")
        # print(f"Traffic load: {nodes_traffic_load}")
        # print(f"Total queueing delay: {queueing_delay}")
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
                    node, sink, queueing_delay)
                # print("intermediate delay is ", intermediate_delay)
                delay[node.id] = intermediate_delay
                # print(f"Delay for node {node.id}: {delay[node.id]}")
        # print(f"All delays: {delay}")
        # Average the delay
        delay_avg = sum(delay.values()) / len(delay)
        # print(f"Total delay: {delay_sum}")
        return delay_avg

    def __get_network_intermediate_delay(self, src: Node, dst: Node, queueing_delay: dict):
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
        # Create an empty set to store the nodes in the routing path
        routing_nodes = set()
        # print routing_tuples
        for rt in routing_tuples:
            routing_nodes.add(rt[0])
            routing_nodes.add(rt[1])
        # print all nodes in the routing nodes set
        # for node_ in routing_nodes:
        #     print(f"{node_.id}-", end='')
        # print()
        # Noise scale factor
        noise_scale_factor = noise_std * len(routing_nodes)
        # print(f"Noise scale factor: {noise_scale_factor}")
        # Queuing delay for each intermediate node from the source to the sink
        queuing_delay_path = {}
        for node_ in routing_nodes:
            destination = node_
            if destination.id > 0:
                queuing_delay_path[destination.id] = queueing_delay[destination.id]
        # print(f"Queuing delay path: {queuing_delay_path}")
        queuing = sum(queuing_delay_path.values())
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
            queuing + np.random.normal(0, noise_scale_factor)
        if delay < 10e3:
            delay = delay * 2
        # print(f"Delay: {delay}")
        return delay

    def __get_network_throughput(self):
        # Get the throughput for each node
        throughput = {}
        # Get children of the whole network
        children = self.__network.nodes_children()
        # Number of data packets per second
        node_data_pkts_per_second = 1 / (self.__network.data_period+0.6)
        # Number of NA packets per second
        node_na_pkts_per_second = 1 / (self.__network.na_period+0.7)
        # Number of packets per second
        node_traffic_pkts_per_second = node_data_pkts_per_second + \
            node_na_pkts_per_second
        # Organized the routing paths by depth
        paths = self.__network.routes_get_paths_by_depth()
        # Lets loop through the paths from decreasing depth
        for depth in sorted(paths.keys(), reverse=True):
            # print(f"Depth: {depth}")
            # Lets loop through the nodes in the path
            for node in paths[depth]:
                # print(f"Calculating throughput for node {node.id}")
                throughput_obj = Throughput(
                    data_pkts_per_second=node_data_pkts_per_second,
                    na_pkts_per_second=node_na_pkts_per_second)
                # Throughput of the node
                throughput_obj.data_pkts_throughput = \
                    node_data_pkts_per_second
                throughput_obj.na_pkts_throughput = \
                    node_na_pkts_per_second
                # Get the maximum Tx throughput for the node
                throughput_max_tx = self.__network.tsch_throughput_max_tx_pkts()
                throughput_obj.max_tx_throughput_capacity = \
                    throughput_max_tx[node.id]
                # Get the maximum Rx throughput capacity per child
                throughput_max_rx = self.__network.tsch_throughput_max_rx_pkts(
                    node=node)
                for child in children[node.id]:
                    # Check if the child is a immediate child of the node
                    if child in throughput_max_rx:
                        throughput_obj.max_rx_throughput_capacity_per_child[child] = \
                            throughput_max_rx[child]
                # Get the throughput of its children
                for child in children[node.id]:
                    # Check if the child is in the local throughput dictionary
                    if child in throughput and child in throughput_max_rx:
                        if throughput[child].overall_pkts_throughput() > \
                                throughput_obj.max_rx_throughput_capacity_per_child[child]:
                            throughput_obj.rx_data_throughput[child] = \
                                throughput_obj.max_rx_throughput_capacity_per_child[child] * \
                                (node_data_pkts_per_second /
                                    node_traffic_pkts_per_second)
                            throughput_obj.rx_na_throughput[child] = \
                                throughput_obj.max_rx_throughput_capacity_per_child[child] * \
                                (node_na_pkts_per_second /
                                    node_traffic_pkts_per_second)
                        else:
                            throughput_obj.rx_data_throughput[child] = \
                                throughput[child].overall_data_pkts_throughput()
                            throughput_obj.rx_na_throughput[child] = \
                                throughput[child].overall_na_pkts_throughput()
                            # Save the throughput for queueing delay calculation
                            throughput_obj.rx_data_throughput_for_queueing[child] = \
                                throughput[child].overall_data_pkts_throughput()
                            throughput_obj.rx_na_throughput_for_queueing[child] = \
                                throughput[child].overall_na_pkts_throughput()
                # Call overall throughput to update the throughput of the node
                throughput_obj.overall_pkts_throughput()
                # Put throughput object in the throughput dictionary
                throughput[node.id] = throughput_obj
                # Print the throughput object
                # print(throughput[node.id])
        # Calculate the average throughput
        throughput_avg = sum(
            [throughput[node.id].overall_pkts_throughput() for node in self.__network.nodes.values() if node.id > 1]) / len(throughput)
        return throughput, throughput_avg

    def __get_network_power(self, network_throughput: dict):
        # Sample period
        sample_period = 150
        # Get the power for each node
        power = {}
        for node in self.__network.nodes.values():
            if node.id > 1:
                power_comsumption = self.power_consumption_calc(
                    node=node, network_throughput=network_throughput, sample_period=sample_period)
                power[node.id] = power_comsumption
        # Calculate the average power
        power_avg = sum(power.values()) / len(power)
        # print(f"Network average power: {power_avg}")
        return power_avg

    def power_consumption_calc(self, node: Node, network_throughput: dict, sample_period: int = 150):
        # num_rx_slots = node.tsch_get_num_rx()
        # num_tx_slots = node.tsch_get_num_tx()
        # print(f"Calculating power for node {node.id}")
        # print(f"Number of Rx slots: {num_rx_slots}")
        # print(f"Number of Tx slots: {num_tx_slots}")
        power_offset = 8040  # uW
        fra_na = 0
        fra_data = 0
        # fra_rx_na = 0
        # fra_rx_data = 0
        flisten = 0
        energy_tx_na = 140  # uJ
        energy_tx_data = 100  # uJ
        energy_tx_rx_ack = 70  # uJ
        energy_rx_na = 160  # uJ
        energy_rx_data = 130  # uJ
        energy_rx_tx_ack = 55  # uJ
        energy_listen = 110  # uJ
        # Calculate fra_na -  How many NA packets were transmitted
        # in the last 2.5 minutes
        fra_na = network_throughput[node.id].overall_na_pkts_throughput(
        ) * sample_period
        # print(f'Node {node.id} transmitted {fra_na} NA packets')
        # Calculate fra_data -  How many data packets were transmitted
        # in the last 2.5 minutes
        fra_data = network_throughput[node.id].overall_data_pkts_throughput(
        ) * sample_period
        # print(f'Node {node.id} transmitted {fra_data} data packets')
        # print(f'Node {node.id} transmitted {fra_data+fra_na} packets')
        # Tx
        power_tx_na = fra_na * (energy_tx_na + energy_tx_rx_ack)/sample_period
        power_tx_data = fra_data * \
            (energy_tx_data + energy_tx_rx_ack)/sample_period
        power_tx = power_tx_na + power_tx_data
        # Count na packets transmitted by children
        num_na_pkt_tx_children = 0
        # Count data packets transmitted by children
        num_data_pkt_tx_children = 0
        # Calculate flisten - How many times the node was idle listening for each child
        for child in network_throughput[node.id].rx_data_throughput:
            # How many data packets did the child transmit
            child_data_pkts = network_throughput[child].overall_data_pkts_throughput(
            ) * sample_period
            # print(
            #     f'Node {node.id} received {child_data_pkts} data packets from child {child}')
            # How many NA packets did the child transmit
            child_na_pkts = network_throughput[child].overall_na_pkts_throughput(
            ) * sample_period
            # print(
            #     f'Node {node.id} received {child_na_pkts} NA packets from child {child}')
            # Total number of packets received from the child
            child_pkts = child_data_pkts + child_na_pkts
            # print(
            #     f'Node {node.id} received {child_pkts} packets from child {child}')
            # What is the capacity of the child in terms of data packets
            child_data_pkts_capacity = network_throughput[
                node.id].max_rx_throughput_capacity_per_child[child] * sample_period
            # print(
            #     f'Node {node.id} can receive {child_data_pkts_capacity} data packets from child {child}')
            # How many times the node was idle listening for the child
            idle_listening = child_data_pkts_capacity - child_pkts
            # print(f'Node {node.id} was idle listening {idle_listening} times')
            idle_listening = idle_listening / sample_period
            # print(
            #     f'Node {node.id} was idle listening {idle_listening} per second')
            flisten += idle_listening
            # Update the number of NA packets transmitted by children
            num_na_pkt_tx_children += child_na_pkts
            # Update the number of data packets transmitted by children
            num_data_pkt_tx_children += child_data_pkts
        # print(f'Node {node.id} received {num_na_pkt_tx_children} NA packets')
        # print(f'Node {node.id} received {num_data_pkt_tx_children} data packets')
        # Rx
        power_rx_na = num_na_pkt_tx_children * \
            (energy_rx_na + energy_rx_tx_ack)/sample_period
        power_rx_data = num_data_pkt_tx_children * \
            (energy_rx_data + energy_rx_tx_ack)/sample_period
        power_rx = power_rx_na + power_rx_data + flisten * energy_listen
        # Total power
        power = power_offset + power_tx + power_rx
        # print(
        #     f"Power consumption for node {node.id} when transmitting {fra_data+fra_na} packets: {power_tx}")
        # print(
        #     f"Power consumption for node {node.id} when receiving {num_na_pkt_tx_children+num_data_pkt_tx_children} packets: {power_rx}")
        # print(f"Power consumption for node {node.id}: {power}")
        return power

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
            delay[node.id] = node.delay_get_average_worst_case(num_samples=20)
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
            # print(f"Cooja power for node {node.id}: {power[node.id]}")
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

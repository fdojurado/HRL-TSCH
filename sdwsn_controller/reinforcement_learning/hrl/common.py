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
import types
import math
from typing import Dict, Tuple

import numpy as np
from sdwsn_controller.node.node import Node
from sdwsn_controller.routing.shortest_path import ShortestPath
from sdwsn_controller.routing.mst import MinimumSpanningTree

ROUTING_PROTOCOLS = {
    "ShortestPath":  ShortestPath,
    "MST": MinimumSpanningTree
}

user_requirements = types.SimpleNamespace()
user_requirements.BALANCED = (0.4, 0.3, 0.3)
user_requirements.ENERGY = (0.8, 0.1, 0.1)
user_requirements.DELAY = (0.1, 0.8, 0.1)
user_requirements.RELIABILITY = (0.1, 0.1, 0.8)
user_requirements.ALL = [user_requirements.BALANCED, user_requirements.ENERGY,
                         user_requirements.DELAY, user_requirements.RELIABILITY]


class Slot:
    def __init__(
            self,
            ch: int,
            ts: int
    ) -> None:
        """
        Initialize a slot.
        Args:
            ch (int): The slot channel.
            ts (int): The slot timeslot.
        """
        # assert isinstance(action, int)
        assert isinstance(ch, int)
        assert isinstance(ts, int)
        # self.action = action
        self.ch = ch
        self.ts = ts


def normalize(x: float, max_val: float, min_val: float) -> float:
    """
    Normalize a value to the range [0, 1] given a maximum and minimum value.

    Args:
        x (float): The value to be normalized.
        max_val (float): The maximum possible value.
        min_val (float): The minimum possible value.

    Returns:
        float: The normalized value.
    """
    return (x - min_val) / (max_val - min_val)


def nodes_prime_assignments(number_sensors: int) -> Tuple[Dict[int, int], int, int]:
    """
    Assign prime numbers to each sensor node in the network.

    Args:
        number_sensors (int): The number of sensors in the network.

    Returns:
        Tuple[Dict[int, int], int, int]: A tuple containing the prime assignments for each node,
            the minimum prime number, and the maximum prime number.
    """
    prime_assignments = {}
    current_prime = 3
    for node in range(1, number_sensors+1):
        # Check if the current prime is a prime number
        prime = True
        for i in range(2, int(math.sqrt(current_prime))+1):
            if current_prime % i == 0:
                prime = False
                break
        # If the current prime is not prime, increment it until we find a prime
        while not prime:
            current_prime += 1
            prime = True
            for i in range(2, int(math.sqrt(current_prime))+1):
                if current_prime % i == 0:
                    prime = False
                    break
        # Assign the prime number to the current pair
        prime_assignments[node] = current_prime
        # Increment the prime number for the next pair
        current_prime += 1
    prime_assignments[0] = 2
    minimum = 0
    maximum = max(prime_assignments.values())
    return prime_assignments, minimum, maximum


def get_obs_all_nodes(network: object, max_ch: int, max_sf: int,
                      min_value: float, max_value: float,
                      nodes_prime_assignments: Dict[int, int]) -> np.ndarray:
    """
    Get observations from all sensor nodes in the network and the routing matrix.

    Args:
        network (object): The network object.
        max_ch (int): The maximum number of channels.
        max_sf (int): The maximum number of spreading factors.
        min_value (float): The minimum possible value for the observations.
        max_value (float): The maximum possible value for the observations.
        nodes_prime_assignments (Dict[int, int]): A dictionary containing the prime assignments
            for each node.

    Returns:
        np.ndarray: A 1D array containing the observations from all sensor nodes and the routing matrix.
    """
    obs = np.zeros((len(nodes_prime_assignments)-1, max_ch, max_sf))
    for node in network.nodes.values():
        if node.id != 0:
            obs_per_node = get_obs_per_node(max_ch=max_ch, max_sf=max_sf,
                                            min_value=min_value, max_value=max_value,
                                            nodes_prime_assignments=nodes_prime_assignments,
                                            node=node)
            obs[(node.id-1), :, :] = obs_per_node.reshape((max_ch, max_sf))
    obs = obs.flatten()
    # Get route obs
    route_obs = get_route_obs(network=network,
                              number_sensors=len(nodes_prime_assignments))
    obs = np.append(obs, route_obs)
    return obs


def get_tsch_schedules(network: object, max_ch: int, max_sf: int) -> np.ndarray:
    """
    Get the overall TSCH schedule occupation for all nodes in the network.

    Args:
        network (object): The network object.
        max_ch (int): The maximum number of channels.
        max_sf (int): The maximum number of timeslots.

    Returns:
        np.ndarray: A 1D array containing the overall TSCH schedule occupation for all nodes in the network.
    """
    tsch_schedules_array = np.zeros((max_ch, max_sf))
    for node in network.nodes.values():
        for sch in node.tsch_get().values():
            # We assume that for every Tx slot,
            # there is a corresponding Rx slot
            if sch.schedule_type == 1:  # Tx?
                tsch_schedules_array[sch.ch, sch.ts] = 1
    tsch_schedules_array = tsch_schedules_array.flatten()
    return tsch_schedules_array


def get_obs_link(network: object, max_ch: int, max_sf: int,
                 min_value: float, max_value: float,
                 nodes_prime_assignments: Dict[int, int],
                 link: Tuple[int, int]) -> np.ndarray:
    """
    Get observations from the given link in the network.

    Args:
        network (object): The network object.
        max_ch (int): The maximum number of channels.
        max_sf (int): The maximum number of spreading factors.
        min_value (float): The minimum possible value for the observations.
        max_value (float): The maximum possible value for the observations.
        nodes_prime_assignments (Dict[int, int]): A dictionary containing the prime assignments
            for each node.
        link (Tuple[int, int]): The link tuple.

    Returns:
        np.ndarray: A 1D array containing the observations from all sensor nodes and the routing matrix.
    """
    # network.tsch_print()
    src = network.nodes_get(link[0])
    dst = network.nodes_get(link[1])
    obs_src = get_obs_per_node(max_ch=max_ch, max_sf=max_sf,
                               min_value=min_value, max_value=max_value,
                               nodes_prime_assignments=nodes_prime_assignments,
                               node=src)
    # print(f"observation src: {obs_src}")
    obs_dst = get_obs_per_node(max_ch=max_ch, max_sf=max_sf,
                               min_value=min_value, max_value=max_value,
                               nodes_prime_assignments=nodes_prime_assignments,
                               node=dst)
    # print(f"observation dst: {obs_dst}")
    obs = np.append(obs_src, obs_dst)
    # print(f"observation append: {obs}")
    # Append the overall TSCH schedule occupation
    tsch_schedules_array = get_tsch_schedules(
        network=network, max_ch=max_ch, max_sf=max_sf)
    obs = np.append(obs, tsch_schedules_array)
    # print(f"observation append 2: {obs}")
    # Get route obs
    route_obs = get_route_obs(network=network,
                              number_sensors=len(nodes_prime_assignments))
    obs = np.append(obs, route_obs)
    return obs


def get_route_obs(network: object, number_sensors: int) -> np.ndarray:
    """
    Generates an observation array of shape (number_sensors, number_sensors) representing
    the current routing state of the network.

    Args:
        network (object): the network object
        number_sensors (int): the number of sensors in the network

    Returns:
        np.ndarray: a flattened array representing the routing state of the network
    """
    routes_array = np.zeros((number_sensors, number_sensors))
    for node, routes in network.routes_get().items():
        for route in routes.values():
            route_pair = (
                node.id, network.nodes_get(route.nexthop_id).id)
            routes_array[route_pair] = 1
    # print(f"routing matrix: {routes_array}")
    routes_array = routes_array.flatten()
    return routes_array


def get_obs_per_node(max_ch: int, max_sf: int,
                     min_value: float, max_value: float,
                     nodes_prime_assignments: Dict[tuple, int],
                     node: Node) -> np.ndarray:
    """
    Generates an observation array of shape (max_ch, max_sf) representing
    the current slot assignments of a specific node in the network.

    Args:
        max_ch (int): the maximum number of channels
        max_sf (int): the maximum number of superframes
        min_value (float): the minimum value for normalization
        max_value (float): the maximum value for normalization
        nodes_prime_assignments (Dict[tuple, int]): a dictionary containing the prime node assignments
        node (Node): the node for which to generate the observation

    Returns:
        np.ndarray: a flattened array representing the channel assignments of the node
    """
    obs = np.zeros((max_ch, max_sf))
    tsch_schedule = node.tsch_get()
    for slot in tsch_schedule.values():
        if slot.schedule_type == 2:
            value = nodes_prime_assignments[0]
        else:
            value = nodes_prime_assignments[slot.dst_id]
        # Normalize the observation
        # obs[slot.ch, slot.ts] = value
        obs[slot.ch, slot.ts] = normalize(
            value, max_val=max_value, min_val=min_value)
    # print(f'obs for node {node.id}: {obs}')
    obs = obs.flatten()
    return obs


def get_timeslots_available(src: Node, dst: Node, max_sf: int):
    """
    Get the timeslots available for transmission and reception between two nodes.

    Args:
        src (Node): The source node.
        dst (Node): The destination node.
        max_sf (int): The maximum slotframe size.

    Returns:
        A set of timeslots that are available for both transmission and reception.
    """
    ts_avail_tx = src.tsch_timeslots_available(sf=max_sf)
    ts_avail_rx = dst.tsch_timeslots_available(sf=max_sf)
    ts_avail = ts_avail_tx & ts_avail_rx
    return ts_avail


def get_reward(controller: object) -> float:
    """
    Calculates the reward for a given controller.

    Args:
        controller (object): the controller object

    Returns:
        float: the reward value
    """
    metrics = controller.calculate_reward(
        controller.alpha,
        controller.beta,
        controller.delta,
        None)
    return metrics

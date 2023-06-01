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


def links_prime_assignments(links: list) -> Tuple[
        Dict[Tuple[int, int], int], int, int]:
    """
    Assigns a prime number to each link in the network.

    Args:
        links (list): A list of links in the network.

    Returns:
        list: A list of links with prime assignments.
        Minimum and maximum prime numbers.
    """
    prime_assignments = {}
    current_prime = 3
    for link in links:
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
        prime_assignments[link] = current_prime
        # Increment the prime number for the next pair
        current_prime += 1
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


def get_tsch_schedules(network: object, max_ch: int, max_sf: int,
                       link_prime_assignments: Dict[Tuple[int, int], int],
                       link_prime_min: int,
                       link_prime_max: int) -> np.ndarray:
    """
    Get the overall TSCH schedule occupation for all nodes in the network.

    Args:
        network (object): The network object.
        max_ch (int): The maximum number of channels.
        max_sf (int): The maximum number of timeslots.

    Returns:
        np.ndarray: A 1D array containing the overall TSCH schedule occupation for all nodes in the network.
    """
    # print("building tsch schedules array")
    tsch_schedules_array = np.zeros((max_ch, max_sf))
    for node in network.nodes.values():
        for sch in node.tsch_get().values():
            # We assume that for every Tx slot,
            # there is a corresponding Rx slot
            if sch.schedule_type == 1:  # Tx?
                dst = network.nodes_get(sch.dst_id)
                # print(f"node {node.id} tx to {dst.id}")
                link = (node.id, dst.id)
                # print(f"link: {link}")
                # Normalize the link prime assignment
                if link not in link_prime_assignments:
                    link = (dst.id, node.id)
                link_normalized = normalize(
                    link_prime_assignments[link], max_val=link_prime_max, min_val=link_prime_min)
                # print(f"link normalized: {link_normalized}")
                tsch_schedules_array[sch.ch, sch.ts] = link_normalized
    tsch_schedules_array = tsch_schedules_array.flatten()
    return tsch_schedules_array


def get_obs_link(network: object, max_ch: int, max_sf: int,
                 min_node_id: float, max_node_id: float,
                 nodes_list: list,
                 link: Tuple[int, int],
                 links_prime_assignments: Dict[Tuple[int, int], int],
                 link_prime_min: int,
                 link_prime_max: int) -> np.ndarray:
    """
    Get observations from the given link in the network.

    Args:
        network (object): The network object.
        max_ch (int): The maximum number of channels.
        max_sf (int): The maximum number of spreading factors.
        min_node_id (float): The minimum node ID.
        max_node_id (float): The maximum node ID.
        nodes_list (list): The list of nodes in the network.
        link (Tuple[int, int]): The link tuple.
        links_prime_assignments (Dict[Tuple[int, int], int]): A dictionary
            containing the prime assignments.
        link_prime_min (int): The minimum prime number.
        link_prime_max (int): The maximum prime number.

    Returns:
        np.ndarray: A 1D array containing the observations from all sensor nodes and the routing matrix.
    """
    # network.tsch_print()
    src = network.nodes_get(link[0])
    dst = network.nodes_get(link[1])
    obs_src = get_obs_per_node(max_ch=max_ch, max_sf=max_sf,
                               min_value=min_node_id, max_value=max_node_id,
                               nodes_list=nodes_list,
                               node=src)
    # print(f"observation src: {obs_src}")
    obs_dst = get_obs_per_node(max_ch=max_ch, max_sf=max_sf,
                               min_value=min_node_id, max_value=max_node_id,
                               nodes_list=nodes_list,
                               node=dst)
    # print(f"observation dst: {obs_dst}")
    obs = np.append(obs_src, obs_dst)
    # print(f"observation append: {obs}")
    # Append the overall TSCH schedule occupation
    tsch_schedules_array = get_tsch_schedules(
        network=network, max_ch=max_ch, max_sf=max_sf,
        link_prime_assignments=links_prime_assignments,
        link_prime_min=link_prime_min,
        link_prime_max=link_prime_max)
    # print(f"tsch schedules array: {tsch_schedules_array}")
    obs = np.append(obs, tsch_schedules_array)
    # print(f"observation append 2: {obs}")
    # Get route obs
    route_obs = get_route_obs(network=network,
                              number_sensors=len(nodes_list),
                              link_prime_assignments=links_prime_assignments,
                              link_prime_min=link_prime_min,
                              link_prime_max=link_prime_max)
    # print(f"route obs: {route_obs}")
    obs = np.append(obs, route_obs)
    return obs


def get_route_obs(network: object, number_sensors: int,
                  link_prime_assignments: Dict[Tuple[int, int], int] = None,
                  link_prime_min: int = None,
                  link_prime_max: int = None) -> np.ndarray:
    """
    Generates an observation array of shape (number_sensors, number_sensors) representing
    the current routing state of the network.

    Args:
        network (object): the network object
        number_sensors (int): the number of sensors in the network
        link_prime_assignments (Dict[Tuple[int, int], int], optional): A dictionary
            containing the prime assignments. Defaults to None.
        link_prime_min (int, optional): The minimum prime number. Defaults to None.
        link_prime_max (int, optional): The maximum prime number. Defaults to None.

    Returns:
        np.ndarray: a flattened array representing the routing state of the network
    """
    routes_array = np.zeros((number_sensors, number_sensors))
    for node, routes in network.routes_get().items():
        for route in routes.values():
            link = (
                node.id, network.nodes_get(route.nexthop_id).id)
            if link not in link_prime_assignments:
                link_aux = (network.nodes_get(route.nexthop_id).id, node.id)
                link_normalized = normalize(
                    link_prime_assignments[link_aux], max_val=link_prime_max, min_val=link_prime_min)
            else:
                link_normalized = normalize(
                    link_prime_assignments[link], max_val=link_prime_max, min_val=link_prime_min)
            routes_array[link] = link_normalized
    # print(f"routing matrix: {routes_array}")
    routes_array = routes_array.flatten()
    return routes_array


def get_obs_per_node(max_ch: int, max_sf: int,
                     min_value: float, max_value: float,
                     nodes_list: list,
                     node: Node) -> np.ndarray:
    """
    Generates an observation array of shape (max_ch, max_sf) representing
    the current slot assignments of a specific node in the network.

    Args:
        max_ch (int): the maximum number of channels
        max_sf (int): the maximum number of superframes
        min_value (float): the minimum value for normalization
        max_value (float): the maximum value for normalization
        nodes_list (list): the list of nodes in the network
        node (Node): the node for which to generate the observation

    Returns:
        np.ndarray: a flattened array representing the cell assignments of the node
    """
    obs = np.zeros((max_ch, max_sf))
    tsch_schedule = node.tsch_get()
    for slot in tsch_schedule.values():
        if slot.schedule_type == 2:
            value = -1
        else:
            value = nodes_list[slot.dst_id]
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

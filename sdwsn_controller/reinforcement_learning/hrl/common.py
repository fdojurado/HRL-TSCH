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

import numpy as np
import math
from functools import reduce
from typing import Dict, List


def normalize(x: float, max: float, min: float) -> float:
    return (x - min) / (max - min)


def initialize_prime_assignments(number_sensors: int):
    # All possible links combinations
    n = number_sensors
    pairs = []
    # Generate all possible pairs of positive integers a and b
    for a in range(0, n+1):
        for b in range(0, n+1):
            if a > 0 and b > 0 and a != b:
                pairs.append((a, b))

    # Assign unique prime numbers to each pair
    prime_assignments = {}
    current_prime = 2
    for pair in pairs:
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
        prime_assignments[pair] = current_prime
        # Increment the prime number for the next pair
        current_prime += 1
    # Print the prime assignments for each pair
    # for pair in pairs:
    #     print(pair, prime_assignments[pair])
    minimum = min(prime_assignments.values())
    maximum = max(prime_assignments.values())**3
    return pairs, prime_assignments, minimum, maximum


def calculate_prime(list_of_pairs: List[tuple],
                    prime_assignments: Dict[tuple, int]):
    prime_numbers = []
    for pair in list_of_pairs:
        prime_number = prime_assignments[pair]
        # print(f"prime number: {prime_number} to pair: {pair}")
        prime_numbers.append(prime_number)
    # print(prime_numbers)
    result = reduce(lambda x, y: x*y, prime_numbers)
    # print(f"prime numbers multiplication: {result}")  # Output: 120
    return result


def list_of_rt_links(network: object):
    list_rt_pairs = []
    for node, routes in network.routes_get().items():
        for route in routes.values():
            route_pair = (
                node.id, network.nodes_get(route.nexthop_id).id)
            list_rt_pairs.append(route_pair)
    return list_rt_pairs


def get_obs(network: object, max_ch: int, max_sf: int,
            min_value: float, max_value: float,
            prime_assignments: Dict[tuple, int]) -> np.ndarray:
    # network.tsch_print()
    ntwk_tsch_schedule = network.tsch_network_schedules()
    non_empty_cells = [(i, j)
                       for (i, j), cell in np.ndenumerate(ntwk_tsch_schedule) if cell]
    # print(f"non empty cells: {non_empty_cells}")
    obs = np.zeros((max_ch, max_sf))
    # print(ntwk_tsch_schedule)
    for idx in non_empty_cells:
        cell = ntwk_tsch_schedule[idx]
        if len(cell) > 0:
            # print(cell)
            prime_mult = calculate_prime(cell, prime_assignments)
            obs[idx] = normalize(prime_mult, max=max_value, min=min_value)
    obs = obs.flatten()
    # print(obs)
    # Append the routing table
    list_rt_pairs = list_of_rt_links(network=network)
    # print(f"list of rt pairs: {list_rt_pairs}")
    prime_mult = calculate_prime(list_rt_pairs, prime_assignments)
    rt_norm = normalize(prime_mult, max=max_value, min=min_value)
    # print(f'rt_norm: {rt_norm}')
    obs = np.append(obs, rt_norm)
    return obs


def get_reward(controller: object) -> float:
    metrics = controller.calculate_reward(
        controller.alpha,
        controller.beta,
        controller.delta,
        None)
    return metrics

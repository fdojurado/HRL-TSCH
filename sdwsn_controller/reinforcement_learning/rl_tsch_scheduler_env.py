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
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
import random
from functools import reduce


from sdwsn_controller.tsch.schedule import cell_type
from sdwsn_controller.node.node import Node
from sdwsn_controller.routing.shortest_path import ShortestPath
from sdwsn_controller.routing.mst import MinimumSpanningTree

ROUTING_PROTOCOLS = {
    "ShortestPath":  ShortestPath,
    "MST": MinimumSpanningTree
}


class Link:
    def __init__(
            self,
            # 0 add, 1 remove
            action: int,
            link: tuple,
            ch: int,
            ts: int
    ) -> None:
        self.action = action
        self.link = link
        self.ch = ch
        self.ts = ts


class RLTSCHSchedulerEnv(gym.Env):

    def __init__(
            self,
            controller: object,
            network: object,
            max_ch: int,
            max_sf: int,
            **kwargs
    ) -> None:
        super(RLTSCHSchedulerEnv, self).__init__()
        # Routing paths
        self.paths = {}
        # Variable to control the environment initialization
        self.env_running = False
        # We need to define explicitly the number of sensor nodes
        self.number_sensors = 4
        self.controller = controller
        self.network = network
        # self.max_ts = max_ts
        self.max_ch = max_ch
        self.max_sf = max_sf
        self.links_array = np.empty((self.max_sf, self.max_ch))
        # Define action and observation space
        self.actions_dict = {}
        self._initialize_prime_assignments(self.number_sensors)
        count = 0
        action_type = 0
        for _ in range(2):
            for pair in self.pairs:
                for ch in range(self.max_ch):
                    for ts in range(self.max_sf):
                        self.actions_dict[count] = Link(
                            action_type, pair, ch, ts)
                        count += 1
            action_type += 1
        # Print all possible actions
        # for key, value in self.actions_dict.items():
        #     print(f'{key}, -> {value.action}, {value.link}, {value.ch}, {value.ts}')
        # These are the total of combinations of links, ch, ts
        n_actions = len(self.actions_dict)
        self.action_space = spaces.Discrete(n_actions)
        self.n_observations = self.max_ch * self.max_sf + \
            4  # links + routing + power + energy + latency
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(self.n_observations, ), dtype=np.float32)

    def _initialize_prime_assignments(self, number_sensors: int = 4):
        # All possible links combinations
        self.n = number_sensors
        self.pairs = []
        # Generate all possible pairs of positive integers a and b
        for a in range(0, self.n+1):
            for b in range(0, self.n+1):
                if a > 0 and b > 0 and a != b:
                    self.pairs.append((a, b))

        # Assign unique prime numbers to each pair
        self.prime_assignments = {}
        current_prime = 2
        for pair in self.pairs:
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
            self.prime_assignments[pair] = current_prime
            # Increment the prime number for the next pair
            current_prime += 1
        # Print the prime assignments for each pair
        # for pair in self.pairs:
        #     print(pair, self.prime_assignments[pair])
        self.min = min(self.prime_assignments.values())
        self.max = max(self.prime_assignments.values())**3

    def _normalize(self, x: float) -> float:
        return (x - self.min) / (self.max - self.min)

    def _calculate_prime(self, list_of_pairs):
        prime_numbers = []
        for pair in list_of_pairs:
            prime_number = self.prime_assignments[pair]
            # print(f"prime number: {prime_number} to pair: {pair}")
            prime_numbers.append(prime_number)
        # print(prime_numbers)
        result = reduce(lambda x, y: x*y, prime_numbers)
        # print(f"prime numbers multiplication: {result}")  # Output: 120
        return result

    def _list_of_rt_links(self):
        list_rt_pairs = []
        for node, routes in self.network.routes_get().items():
            for route in routes.values():
                route_pair = (
                    node.id, self.network.nodes_get(route.nexthop_id).id)
                list_rt_pairs.append(route_pair)
        return list_rt_pairs

    def _get_obs(self) -> np.ndarray:
        # self.network.tsch_print()
        ntwk_tsch_schedule = self.network.tsch_network_schedules()
        non_empty_cells = [(i, j)
                           for (i, j), cell in np.ndenumerate(ntwk_tsch_schedule) if cell]
        # print(f"non empty cells: {non_empty_cells}")
        obs = np.zeros((self.max_ch, self.max_sf))
        # print(ntwk_tsch_schedule)
        for idx in non_empty_cells:
            cell = ntwk_tsch_schedule[idx]
            if len(cell) > 0:
                # print(cell)
                prime_mult = self._calculate_prime(cell)
                obs[idx] = self._normalize(prime_mult)
        obs = obs.flatten()
        # print(obs)
        # Append the routing table
        list_rt_pairs = self._list_of_rt_links()
        # print(f"list of rt pairs: {list_rt_pairs}")
        prime_mult = self._calculate_prime(list_rt_pairs)
        rt_norm = self._normalize(prime_mult)
        # print(f'rt_norm: {rt_norm}')
        obs = np.append(obs, rt_norm)
        return obs

    def _get_reward(self) -> float:
        metrics = self.controller.calculate_reward(
            self.controller.alpha,
            self.controller.beta,
            self.controller.delta,
            None)
        return metrics

    def step(self, action: int):
        # Execute one time step within the environment
        # action is the index of combination of link, ch, ts
        action_type = self.actions_dict[action].action
        link = self.actions_dict[action].link
        ch = self.actions_dict[action].ch
        ts = self.actions_dict[action].ts
        src = self.network.nodes_get(link[0])
        dst = self.network.nodes_get(link[1])
        # print(
        #     f"action #: {action}, type: {action_type}, link: {link}, \
        #     ch: {ch}, ts: {ts}")
        # Check if the link exist in the routing table, otherwise we penalize
        # otherwise we penalize the action
        list_rt_links = self._list_of_rt_links()
        try:
            match action_type:
                case 0:
                    # If the link is not in the routing table, we penalize the
                    # action
                    if link not in list_rt_links:
                        # print(f"the link {link} does not exist\
                        #     in the routing table")
                        return None, -4, True, {}
                    # We first add the Tx link at the given timeslot
                    add_tx = src.tsch_add_link(
                        cell_type.UC_TX, ch=ch, ts=ts, dst=dst.id)
                    # We penalize the action if the Tx slot cannot be added
                    if add_tx is None:
                        return None, -4, True, {}
                    # Add Rx slot
                    add_rx = dst.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts)
                    # We penalize the action if the Rx slot cannot be added
                    if add_rx is None:
                        return None, -4, True, {}
                case 1:
                    # If the link is not in the TSCH scheduler, we penalize the
                    # action
                    coordinates = src.tsch_link_at(ch=ch, ts=ts)
                    if (not src.tsch_link_exists(dst.id)) or (coordinates is None):
                        msg = f"cannot remove link {link} at ({ch},{ts}) as \
                                it does not exist in {src.id}"
                        raise Exception(msg)
                    # We first remove the Tx link at the given timeslot
                    src.tsch_remove_link(ch=ch, ts=ts)
                    # if remove_tx is None:
                    #     return None, -4, True, {}
                    # Remove Rx slot
                    dst.tsch_remove_link(ch=ch, ts=ts)
                    # if remove_rx is None:
                    #     return None, -4, True, {}
                # case 2:
                #     #  We send the current schedule to all nodes
                #     # print("sending current schedule")
                #     pass
        except Exception:
            # print(f"Exception: {e}")
            pass
        # Check if the action is valid, an action is valid if
        # the TSCH schedule covers all the links in the routing table
        for rt in list_rt_links:
            # print(f"rt: {rt}")
            src = self.network.nodes_get(rt[0])
            dst = self.network.nodes_get(rt[1])
            # print(f"src: {src.id}, dst: {dst.id}")
            if not src.tsch_link_exists(dst.id):
                # print(f"The route {rt} does not exist in the TSCH schedule")
                return None, -4, True, {}
        # All good, we can now run the simulation
        self.controller.send_tsch_schedules()
        # We now wait until we reach the processing_window
        while (not self.controller.wait()):
            # print("resending schedules")
            self.controller.send_tsch_schedules()
        # The observations is an array of the current TSCH schedule,
        # user requirements, and power, delay and pdr normalized.
        obs = self._get_obs()
        metrics = self._get_reward()
        # Append to the observations the power, delay and pdr normalized
        obs = np.append(obs, metrics['power_normalized'])
        obs = np.append(obs, metrics['delay_normalized'])
        obs = np.append(obs, metrics['pdr_mean'])
        info = metrics
        reward = metrics['reward']
        # print(f"obs: {obs}, reward: {reward}")
        return obs, reward, False, info

    def reset(self):
        # print("resetting environment")
        # Select the routing protocol to run
        select_routing_protocol = random.choice(list(ROUTING_PROTOCOLS))
        # print(f"selected routing protocol: {select_routing_protocol}")
        # Set the routing protocol
        routing_protocol_class = ROUTING_PROTOCOLS[select_routing_protocol]
        # Reset the state of the environment to an initial state
        self.controller.router = routing_protocol_class(self.network)
        if not self.env_running:
            self.controller.reset()
            self.env_running = True
            self.controller.wait()
        # We get the network links, useful when calculating the routing
        G = self.controller.get_network_links()
        # Run the ShortestPath algorithm with the current links
        self.paths = self.controller.compute_routes(G)
        # Set the initial SF size, this has to be greater that the # sensors
        # We now set the TSCH schedules for the current routing
        self.controller.compute_tsch_schedule(self.paths, self.max_sf)
        # We now set and save the user requirements
        balanced = (0.4, 0.3, 0.3)
        energy = (0.8, 0.1, 0.1)
        delay = (0.1, 0.8, 0.1)
        reliability = (0.1, 0.1, 0.8)
        user_req = [balanced, energy, delay, reliability]
        select_user_req = random.choice(user_req)
        self.controller.user_requirements = select_user_req
        # Send the entire routes
        self.controller.send_routes()
        # Send the entire TSCH schedule
        self.controller.send_tsch_schedules()
        # Wait for the network to settle
        self.controller.wait()
        obs = self._get_obs()
        metrics = self._get_reward()
        # Append to the observations the power, delay and pdr normalized
        obs = np.append(obs, metrics['power_normalized'])
        obs = np.append(obs, metrics['delay_normalized'])
        obs = np.append(obs, metrics['pdr_mean'])
        return obs

    def render(self, mode='console'):
        pass

    def close(self):
        pass

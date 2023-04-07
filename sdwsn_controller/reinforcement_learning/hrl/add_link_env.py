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
import gym
from gym import spaces
import numpy as np
import math
import random
from functools import reduce


from sdwsn_controller.tsch.schedule import cell_type
from sdwsn_controller.tsch.random_scheduler import RandomScheduler
from sdwsn_controller.routing.shortest_path import ShortestPath
from sdwsn_controller.routing.mst import MinimumSpanningTree
from sdwsn_controller.reinforcement_learning.hrl import common

ROUTING_PROTOCOLS = {
    "ShortestPath":  ShortestPath,
    "MST": MinimumSpanningTree
}


class Slot:
    def __init__(
            self,
            # 0 add, 1 remove
            action: int,
            ch: int,
            ts: int
    ) -> None:
        assert isinstance(action, int)
        assert isinstance(ch, int)
        assert isinstance(ts, int)
        self.action = action
        self.ch = ch
        self.ts = ts


class AddLinkEnv(gym.Env):

    def __init__(
            self,
            controller: object,
            network: object,
            max_ch: int,
            max_sf: int,
            link_src: int,
            link_dst: int,
            **kwargs
    ) -> None:
        super(AddLinkEnv, self).__init__()
        # Set the link to assign the best action
        self.link = tuple((link_src, link_dst))
        # Variable to control the environment initialization
        self.env_running = False
        # We need to define explicitly the number of sensor nodes
        self.number_sensors = 4
        self.controller = controller
        self.network = network
        # self.max_ts = max_ts
        self.max_ch = max_ch
        self.max_sf = max_sf
        # Assign prime number to sensor nodes
        self.nodes_prime_assignments, self.nodes_min, self.nodes_max = \
            common.nodes_prime_assignments(self.number_sensors)
        # print(
        #     f'Nodes prime assignments: {self.nodes_prime_assignments} \
        #         min: {self.nodes_min} max: {self.nodes_max}')
        # Define action and observation space
        self.actions_dict = {}
        count = 0
        # Add and remove actions
        for action in range(2):
            for ch in range(self.max_ch):
                for ts in range(self.max_sf):
                    self.actions_dict[count] = Slot(action, ch, ts)
                    count += 1
        # Do nothing action
        # self.actions_dict[count] = Slot(2, 0, 0)
        # Print all possible actions
        # for key, value in self.actions_dict.items():
        #     print(f'{key}, -> {value.action}, {value.ch}, {value.ts}')
        # These are the total of combinations of links, ch, ts
        n_actions = len(self.actions_dict)
        self.action_space = spaces.Discrete(n_actions)
        # of TSCH slots + routing + power + energy + latency
        # user requirements (3)
        self.n_observations = self.max_ch * self.max_sf *\
            self.number_sensors + (self.number_sensors+1) * \
            (self.number_sensors+1) + 6
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(self.n_observations, ), dtype=np.float32)

    def step(self, action: int):
        reward = 0
        done = False
        # Execute one time step within the environment
        # action is the index of combination of ch, ts
        # self.network.tsch_print()
        action_type = self.actions_dict[action].action
        ch = self.actions_dict[action].ch
        ts = self.actions_dict[action].ts
        src = self.network.nodes_get(self.link[0])
        dst = self.network.nodes_get(self.link[1])
        # print(
        #     f"action #: {action} (type:{action_type}) link: {self.link} ch: {ch}, ts: {ts}")
        # Check if the link exist in the routing table, otherwise we penalize
        if not self.network.routes_link_exist(src=src, dst=dst):
            return None, -1, True, {}
        # Match action with the action space
        try:
            match action_type:
                case 0:
                    # We first add the Tx link at the given timeslot
                    add_tx = src.tsch_add_link(
                        cell_type.UC_TX, ch=ch, ts=ts, dst=dst.id)
                    # We penalize the action if the Tx slot cannot be added
                    if add_tx is None:
                        reward -= 1
                        done = True
                        raise Exception("cannot add link")
                    reward += 2
                    # Add Rx slot
                    add_rx = dst.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts)
                    # We penalize the action if the Rx slot cannot be added
                    if add_rx is None:
                        reward -= 1
                        done = True
                        raise Exception("cannot add link")
                    reward += 2
                case 1:
                    # If the link is not in the TSCH scheduler, we terminate
                    # the episode
                    coordinates = src.tsch_link_at(ch=ch, ts=ts)
                    if (coordinates is None or coordinates.dst_id != dst.id):
                        # print(f"cannot remove link {self.link} at ({ch},{ts}) as \
                        #         it does not exist in {src.id}")
                        reward -= 1
                        done = True
                        raise Exception("cannot remove link")
                    reward += 2
                    # Remove Tx slot
                    src.tsch_remove_link(ch=ch, ts=ts)
                    # Remove Rx slot
                    dst.tsch_remove_link(ch=ch, ts=ts)
                    # Check if the action is valid, an action is valid if
                    # it has at least one slot to dst in the TSCH schedule
                    if not src.tsch_link_exists(dst.id):
                        # print(f"The route {rt} does not exist in the \
                        # TSCH schedule")
                        reward -= 1
                        done = True
                        raise Exception("cannot remove link")
                    reward += 2
                # case 2:
                #     # Do nothing
                #     pass
        except Exception as e:
            pass
        # All good, we can now run the simulation
        # The observations is an array of the current TSCH schedule,
        # user requirements, and power, delay and pdr normalized.
        obs = common.get_obs_all_nodes(network=self.network,
                                       max_ch=self.max_ch, max_sf=self.max_sf,
                                       min_value=self.nodes_min, max_value=self.nodes_max,
                                       nodes_prime_assignments=self.nodes_prime_assignments)
        user_requirements = self.controller.user_requirements
        if not done:
            self.controller.send_tsch_schedules()
            # We now wait until we reach the processing_window
            while (not self.controller.wait()):
                # print("resending schedules")
                self.controller.send_tsch_schedules()
            metrics = common.get_reward(controller=self.controller)
            obs = np.append(obs, user_requirements)
            obs = np.append(obs, metrics['power_normalized'])
            obs = np.append(obs, metrics['delay_normalized'])
            obs = np.append(obs, metrics['pdr_mean'])
            reward += metrics['reward']
        else:
            obs = np.append(obs, user_requirements)
            obs = np.append(obs, -1)
            obs = np.append(obs, -1)
            obs = np.append(obs, -1)
        info = {}
        return obs, reward, done, info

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
        obs = common.get_obs_all_nodes(network=self.network,
                                       max_ch=self.max_ch, max_sf=self.max_sf,
                                       min_value=self.nodes_min, max_value=self.nodes_max,
                                       nodes_prime_assignments=self.nodes_prime_assignments)
        obs = np.append(obs, self.controller.user_requirements)
        obs = np.append(obs, -1)
        obs = np.append(obs, -1)
        obs = np.append(obs, -1)
        return obs

    def render(self, mode='console'):
        pass

    def close(self):
        pass

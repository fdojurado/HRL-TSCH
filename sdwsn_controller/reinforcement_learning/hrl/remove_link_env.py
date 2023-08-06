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
import random


from sdwsn_controller.reinforcement_learning.hrl import common


class RemoveLinkEnv(gym.Env):

    def __init__(
            self,
            controller: object,
            network: object,
            max_ch: int,
            max_sf: int,
            render_mode=None,
            **kwargs
    ) -> None:
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        super(RemoveLinkEnv, self).__init__()
        self.run_in_cooja = kwargs.get('run_in_cooja')
        # Set the link to assign the best action
        # Variable to control the environment initialization
        self.env_running = False
        # We need to define explicitly the number of sensor nodes
        self.number_sensors = 10
        self.controller = controller
        self.network = network
        # self.max_ts = max_ts
        self.max_ch = max_ch
        self.max_sf = max_sf
        # list of nodes range (1, self.number_sensors+1)
        self.nodes = list(range(0, self.number_sensors+1))
        # Max node id in the nodes list
        self.max_node_id = max(self.nodes)
        # Min node id in the nodes list
        self.min_node_id = min(self.nodes)
        # Print nodes, max and min node id
        # print(f"nodes: {self.nodes}, max_node_id: {self.max_node_id}, \
        #         min_node_id: {self.min_node_id}")
        # Another observation is the link to remove
        self.link = None
        # Define action and observation space
        self.actions_dict = {}
        count = 0
        # Add and remove actions
        # for action in range(2):
        for ch in range(self.max_ch):
            for ts in range(self.max_sf):
                self.actions_dict[count] = common.Slot(ch, ts)
                count += 1
        # Do nothing action
        # self.actions_dict[count] = Slot(2, 0, 0)
        # Print all possible actions
        # for key, value in self.actions_dict.items():
        #     print(f'{key}, -> {value.action}, {value.ch}, {value.ts}')
        # These are the total of combinations of links, ch, ts
        n_actions = len(self.actions_dict)
        self.action_space = spaces.Discrete(n_actions)
        # Observation space: routing matrix (No. of sensors x No. of sensors),
        # TSCH schedule (max_ch x max_sf),
        # user requirements (alpha, beta, gamma),
        # normalized power consumption, normalized delay, and
        # normalized reliability
        self.n_observations = self.max_ch * self.max_sf * 3 + \
            (self.number_sensors+1)*(self.number_sensors+1) + 6 + 1
        self.observation_space = spaces.Box(low=-1, high=1,
                                            shape=(self.n_observations, ), dtype=np.float32)

    def step(self, action: int):
        reward = 0
        done = False
        # Execute one time step within the environment
        # action is the index of combination of ch, ts
        # self.network.tsch_print()
        ch = self.actions_dict[action].ch
        ts = self.actions_dict[action].ts
        # set src and dst nodes
        src = self.network.nodes_get(self.link[0])
        dst = self.network.nodes_get(self.link[1])
        # print(
        #     f"action #: {action} link: {self.link} ch: {ch}, ts: {ts}")
        # Check if the link exist in the routing table, otherwise we penalize
        # if not self.network.routes_link_exist(src=src, dst=dst):
        #     return None, -1, True, {}
        # Match action with the action space
        # we terminate the episode if the link is not in the TSCH scheduler
        #  or the destination doesn't match
        try:
            coordinates = src.tsch_link_at(ch=ch, ts=ts)
            if (coordinates is None):
                # print(f"cannot remove link {self.link} at ({ch},{ts}) as \
                #         it does not exist in {src.id}")
                # Raise an exception and give a penalty
                reward -= 1
                raise Exception("Link does not exist")
            reward += 1
            if coordinates.dst_id != dst.id:
                # print(f"cannot remove link {self.link} at ({ch},{ts}) as \
                #         dst {dst.id} doest not exist in {src.id}")
                reward -= 1
                raise Exception("Link dst does not match")
            reward += 1
        except Exception as e:
            # print("Exception: ", e)
            obs, _, info = self.get_obs()
            return obs, reward, True, False, info
        # Remove Tx slot
        src.tsch_remove_link(ch=ch, ts=ts)
        # Remove Rx slot
        dst.tsch_remove_link(ch=ch, ts=ts)
        #  Get the observations and reward
        obs, obs_reward, info = self.get_obs()
        # We end the episode if there is only one more slot
        # to dst in the TSCH schedule
        if ((src.tsch_links_to_destination(dst.id) < 2)):
            done = True
        reward += obs_reward
        if not self.network.tsch_network_schedule_check():
            self.network.tsch_print(format_row=False)
            print("RL: Error in the TSCH schedule")
            return None
        return obs, reward, done, False, info

    def get_obs(self):
        obs = common.get_obs_link(network=self.network,
                                  max_ch=self.max_ch, max_sf=self.max_sf,
                                  min_node_id=self.min_node_id,
                                  max_node_id=self.max_node_id,
                                  nodes_list=self.nodes,
                                  link=self.link,
                                  links_prime_assignments=self.link_prime_assignments,
                                  link_prime_max=self.link_prime_max,
                                  link_prime_min=self.link_prime_min)
        # Get user requirements
        user_req_obs = np.array(self.controller.user_requirements).flatten()
        # print(f"user_req_obs: {user_req_obs}")
        obs = np.append(obs, user_req_obs)
        # Attach the link to remove
        obs = np.append(obs, self.link_normalized)
        # Get metrics
        # We now save the observations with reward
        metrics = common.get_reward(controller=self.controller)
        obs = np.append(obs, metrics['power_normalized'])
        obs = np.append(obs, metrics['delay_normalized'])
        obs = np.append(obs, metrics['throughput_normalized'])
        return obs, metrics['reward'], metrics

    def stop(self):
        self.env_running = False

    def set_link_prime_assignments(self, link_prime_assignments: dict,
                                   link_prime_min: int, link_prime_max: int):
        self.link_prime_assignments = link_prime_assignments
        self.link_prime_min = link_prime_min
        self.link_prime_max = link_prime_max

    def set_link(self, link: tuple, link_normalized: float):
        self.link = link
        self.link_normalized = link_normalized

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        # print("resetting environment")
        # Select the routing protocol to run
        # select_routing_protocol = random.choice(list(common.ROUTING_PROTOCOLS))
        # print(f"selected routing protocol: {select_routing_protocol}")
        # Set the routing protocol
        # routing_protocol_class = common.ROUTING_PROTOCOLS[select_routing_protocol]
        routing_protocol_class = common.ROUTING_PROTOCOLS['ShortestPath']
        # Reset the state of the environment to an initial state
        self.controller.router = routing_protocol_class(self.network)
        if not self.env_running:
            self.env_running = True
            self.controller.reset()
            self.controller.wait()
        # We get the network links, useful when calculating the routing
        G = self.controller.get_network_links()
        # Print the network links
        # print(f"network links: {G.edges}")
        # Set link prime numbers
        self.link_prime_assignments, \
            self.link_prime_min, self.link_prime_max = \
            common.links_prime_assignments(
                G.edges)
        # print(f"link_prime_assignments: {self.link_prime_assignments}, \
        #         link_prime_max: {self.link_prime_max}, \
        #         link_prime_min: {self.link_prime_min}")
        # Run the ShortestPath algorithm with the current links
        self.paths = self.controller.compute_routes(G)
        # print(f"paths: {self.paths}")
        # Select a link to remove from the routes links in the network
        self.link = random.choice(self.network.routes_links())
        # print(f"selected link: {self.link}")
        # Is this link in the link prime assignments?
        if self.link not in self.link_prime_assignments:
            # print(f"link {self.link} not in link_prime_assignments")
            self.link_aux = (self.link[1], self.link[0])
            self.link_normalized = common.normalize(
                self.link_prime_assignments[self.link_aux],
                self.link_prime_max,
                self.link_prime_min)
        else:
            self.link_normalized = common.normalize(
                self.link_prime_assignments[self.link],
                self.link_prime_max,
                self.link_prime_min)
        # Print the value of the link prime number
        # print(f"link_normalized: {self.link_normalized}")
        # Set the initial SF size, this has to be greater that the # sensors
        # We now set the TSCH schedules for the current routing
        num_links = random.randint(3, 6)
        self.controller.compute_tsch_schedule(
            self.paths, self.max_sf, link=self.link, num_links=num_links)
        if not self.network.tsch_network_schedule_check():
            self.network.tsch_print(format_row=False)
            print("RL reset: Error in the TSCH schedule")
            return None
        # We now set and save the user requirements
        self.controller.user_requirements = random.choice(
            common.user_requirements.ALL)
        obs, _, info = self.get_obs()
        return obs, info

    def render(self, mode='console'):
        pass

    def close(self):
        pass

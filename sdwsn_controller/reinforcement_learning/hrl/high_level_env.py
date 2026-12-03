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
import types
import os
import random

from stable_baselines3 import DQN

from sdwsn_controller.reinforcement_learning.hrl import common
from sdwsn_controller.reinforcement_learning.hrl.add_link_env import AddLinkEnv
from sdwsn_controller.reinforcement_learning.hrl.remove_link_env import RemoveLinkEnv


SELF_PATH = os.path.dirname(os.path.abspath(__file__))
PRE_TRAINED_MODELS_PATH = os.path.normpath(
    os.path.join(SELF_PATH, "pre_trained"))
ADD_LINK_MODEL_PATH = os.path.normpath(
    os.path.join(PRE_TRAINED_MODELS_PATH, "add.zip"))
RM_LINK_MODEL_PATH = os.path.normpath(
    os.path.join(PRE_TRAINED_MODELS_PATH, "remove.zip"))

action_types = types.SimpleNamespace()
action_types.ADD_LINK = 0
action_types.RM_LINK = 1
# action_types.CURRENT_TSCH_SCHEDULE = 2


class Link:
    def __init__(
            self,
            # 0 add, 1 remove
            action: int,
            src: int,
            dst: int
    ) -> None:
        assert isinstance(action, int)
        assert isinstance(src, int)
        assert isinstance(dst, int)
        self.action = action
        self.src = src
        self.dst = dst


class HighLevelEnv(gym.Env):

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
        super(HighLevelEnv, self).__init__()
        self.prev_obs = None
        self.run_in_cooja = kwargs.get('run_in_cooja')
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
        # print(f"remove_link_models_dict: {self.remove_link_models_dict}")
        # Define the actions
        self.link = None
        self.actions_dict = {}
        # Add link pre-trained model
        self.add_link_env = AddLinkEnv(controller=self.controller,
                                       network=self.network,
                                       max_ch=self.max_ch,
                                       max_sf=self.max_sf,
                                       run_in_cooja=False)
        self.add_link_model = DQN.load(ADD_LINK_MODEL_PATH)
        self.add_link_env.stop()
        self.add_link_model.set_env(self.add_link_env)
        # Remove link pre-trained model
        self.rm_link_env = RemoveLinkEnv(controller=self.controller,
                                         network=self.network,
                                         max_ch=self.max_ch,
                                         max_sf=self.max_sf,
                                         run_in_cooja=False)
        self.rm_link_model = DQN.load(RM_LINK_MODEL_PATH)
        self.rm_link_env.stop()
        self.rm_link_model.set_env(self.rm_link_env)
        # Generate all possible pairs of positive integers a and b
        pairs = [(2, 1), (3, 1), (4, 1), (5, 3), (6, 3),
                 (7, 3), (8, 6), (9, 6), (10, 6)]
        print(f"pairs: {pairs}")
        # Generate all possible actions
        counter = 0
        for pair in pairs:
            # For each pair we create an action:
            # add link and remove link
            self.actions_dict[counter] = Link(action=action_types.ADD_LINK,
                                              src=pair[0], dst=pair[1])
            counter += 1
            self.actions_dict[counter] = Link(action=action_types.RM_LINK,
                                              src=pair[0], dst=pair[1])
            counter += 1
        for key, value in self.actions_dict.items():
            print(
                f"key: {key}, value: {value.action}, {value.src}, {value.dst}")
        n_actions = len(self.actions_dict)
        self.action_space = spaces.Discrete(n_actions)
        # Observation space: routing matrix (No. of sensors x No. of sensors),
        # TSCH schedule (max_ch x max_sf),
        # user requirements (alpha, beta, gamma),
        # normalized power consumption, normalized delay, and
        # normalized reliability
        self.n_observations = (self.number_sensors+1) * \
            (self.number_sensors+1) + \
            (self.max_ch * self.max_sf)+6+1
        self.observation_space = spaces.Box(low=-1, high=1,
                                            shape=(self.n_observations, ), dtype=np.float32)

    def step(self, action: int):
        reward = 0
        # Action type
        action_type = self.actions_dict[action].action
        # Link to be added or removed
        src = self.actions_dict[action].src
        dst = self.actions_dict[action].dst
        # Set the link in the low level environment
        # Also normalize the link
        # TODO: Move this to reset as it is not necessary to do it
        # in every step
        link = (src, dst)
        if link not in self.link_prime_assignments:
            # print(f"link {link} not in link_prime_assignments")
            link_aux = (link[1], link[0])
            self.link_normalized = common.normalize(
                self.link_prime_assignments[link_aux],
                self.link_prime_max,
                self.link_prime_min)
        else:
            self.link_normalized = common.normalize(
                self.link_prime_assignments[link],
                self.link_prime_max,
                self.link_prime_min)
        # Get the action node class
        src_node = self.network.nodes_get(src)
        dst_node = self.network.nodes_get(dst)
        # self.controller.network.tsch_print()
        # print(
        #     f"action #: {action} action type: {action_type} src: {src} dst: {dst}")
        try:
            match action_type:
                case action_types.ADD_LINK:
                    # Check if the link exist in the routing table,
                    # otherwise we penalize
                    if not self.network.routes_link_exist(src=src_node,
                                                          dst=dst_node):
                        # print(
                        #     f"link {src} -> {dst} does not exist in routing table")
                        reward -= 1
                        raise Exception("Link does not exist in routing table")
                    reward += 1
                    # Before adding the link, we make sure that there exists
                    # at least one available timeslot in schedule of src and dst
                    ts_avail = common.get_timeslots_available(
                        src=src_node, dst=dst_node, max_sf=self.max_sf)
                    if (not np.any(ts_avail)):
                        # print(
                        #     f"link {src} -> {dst} does not have available timeslots")
                        reward -= 1
                        raise Exception(
                            "Link does not have available timeslots")
                    reward += 1
                    # print(f"adding link {src} -> {dst}")
                    # Set the link to the low level environment
                    self.add_link_env.set_link(
                        link=link, link_normalized=self.link_normalized)
                    # self.controller.network.tsch_print()
                    # Build the low-level observation for the link just set
                    # (reusing the previous step's observation would describe
                    # the previous link).
                    self.prev_obs, _, _ = self.add_link_env.get_obs()
                    # print(f"obs: {obs}, len: {obs.size}")
                    action, _ = self.add_link_model.predict(
                        self.prev_obs, deterministic=True)
                    # print(f"Action: {action}")
                    self.prev_obs, action_reward, _, _, _ = \
                        self.add_link_env.step(int(action))
                    # print(
                    #     f"Action -> obs: {self.prev_obs}, reward: {action_reward} info: {action_info} done: {action_done}")
                    # Use assert to raise an exception if the action reward is -1
                    assert action_reward > 0
                case action_types.RM_LINK:
                    # self.controller.network.tsch_print()
                    # Before removing the link, we make sure that there exists
                    # at least two available timeslots in schedule of src and dst
                    if src_node.tsch_links_to_destination(dst_node.id) < 2:
                        # print(
                        #     f"link {src} -> {dst} does not have at least two available timeslots")
                        reward -= 1
                        raise Exception(
                            "Link does not have at least two available timeslots")
                    reward += 2
                    # print(f"removing link {src} -> {dst}")
                    # Set the link to the low level environment
                    self.rm_link_env.set_link(
                        link=link, link_normalized=self.link_normalized)
                    # Build the low-level observation for the link just set.
                    self.prev_obs, _, _ = self.rm_link_env.get_obs()
                    # print(f"obs: {obs}, len: {obs.size}")
                    action, _ = self.rm_link_model.predict(
                        self.prev_obs, deterministic=True)
                    # print(f"Action: {action}")
                    self.prev_obs, action_reward, _, _, _ = \
                        self.rm_link_env.step(int(action))
                    # print(
                    #     f"Action -> obs: {self.prev_obs}, reward: {action_reward} info: {action_info} done: {action_done}")
                    # Assert that the action reward is -1
                    # print(f"action reward: {action_reward}")
                    assert action_reward > 0
        except Exception as e:
            # print(f"Exception: {e}")
            obs, _, info = self.get_obs()
            # time.sleep(1)
            return obs, reward, True, False, info
        # Let's decide if we run the environment in Cooja or not
        if self.run_in_cooja:
            # Send the entire TSCH schedule
            self.controller.send_tsch_schedules()
            # Wait for the network to settle
            self.controller.wait()
        # Get the new observation
        new_obs, obs_reward, info = self.get_obs()
        # print(f" new reward: {reward_obs}, action reward: {action_reward}")
        # We are done when we reach the maximum number of steps or
        # when low level environment reward is -1 and done is True
        # done = action_done and action_reward == -1
        # We are done when we reach the maximum number of steps
        reward += obs_reward
        if not self.network.tsch_network_schedule_check():
            self.network.tsch_print(format_row=False)
            print("HL: Error in the TSCH schedule")
            return None
        # time.sleep(1)
        return new_obs, reward, False, False, info

    def get_obs(self):
        # Get routing matrix
        routing_matrix = common.get_route_obs(
            network=self.network,
            number_sensors=len(self.nodes),
            link_prime_assignments=self.link_prime_assignments,
            link_prime_min=self.link_prime_min,
            link_prime_max=self.link_prime_max)
        # Append the overall TSCH schedule occupation
        tsch_matrix = common.get_tsch_schedules(
            network=self.network,
            max_ch=self.max_ch,
            max_sf=self.max_sf,
            link_prime_assignments=self.link_prime_assignments,
            link_prime_min=self.link_prime_min,
            link_prime_max=self.link_prime_max)
        # Append the routing and TSCH schedules
        obs = np.append(routing_matrix, tsch_matrix)
        # Get user requirements
        user_req_obs = np.array(self.controller.user_requirements).flatten()
        # Append user requirements
        obs = np.append(obs, user_req_obs)
        # Attach the link added or removed
        obs = np.append(obs, self.link_normalized)
        # Get metrics
        # We now save the observations with reward None
        metrics = common.get_reward(controller=self.controller)
        # print(f"metrics: {metrics}")
        obs = np.append(obs, metrics['power_normalized'])
        obs = np.append(obs, metrics['delay_normalized'])
        obs = np.append(obs, metrics['throughput_normalized'])
        return obs, metrics['reward'], metrics

    def stop(self):
        self.env_running = False

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        self.prev_obs = None
        # print("resetting environment")
        # Select the routing protocol to run
        # select_routing_protocol = random.choice(list(common.ROUTING_PROTOCOLS))
        # print(f"selected routing protocol: {select_routing_protocol}")
        # Set the routing protocol
        # routing_protocol_class = common.ROUTING_PROTOCOLS[select_routing_protocol]
        routing_protocol_class = common.ROUTING_PROTOCOLS["ShortestPath"]
        # Reset the state of the environment to an initial state
        self.controller.router = routing_protocol_class(self.network)
        if not self.env_running:
            self.env_running = True
            self.controller.reset()
            self.controller.wait()
        # We get the network links, useful when calculating the routing
        G = self.controller.get_network_links()
        # Set link prime numbers
        self.link_prime_assignments, \
            self.link_prime_min, self.link_prime_max = \
            common.links_prime_assignments(
                G.edges)
        # Low level link prime assignments
        self.add_link_env.set_link_prime_assignments(
            link_prime_assignments=self.link_prime_assignments,
            link_prime_min=self.link_prime_min,
            link_prime_max=self.link_prime_max)
        # Low level link prime assignments
        self.rm_link_env.set_link_prime_assignments(
            link_prime_assignments=self.link_prime_assignments,
            link_prime_min=self.link_prime_min,
            link_prime_max=self.link_prime_max)
        # Run the ShortestPath algorithm with the current links
        self.paths = self.controller.compute_routes(G)
        # We now set and save the user requirements
        user_req = random.choice(
            common.user_requirements.ALL)
        self.controller.user_requirements = user_req
        # We now set the TSCH schedules for the current routing
        if user_req == common.user_requirements.ENERGY:
            num_links = random.randint(1, 3)
        else:
            # Randomly select the number of links to add
            num_links = 0
        self.controller.compute_tsch_schedule(
            self.paths, self.max_sf, num_links=num_links)
        if not self.network.tsch_network_schedule_check():
            self.network.tsch_print(format_row=False)
            print("HL reset: Error in the TSCH schedule")
            return None
        # If we are running the environment in Cooja, we need to send the
        # TSCH schedules
        if self.run_in_cooja:
            # Send the entire routing table
            self.controller.send_routes()
            # Send the entire TSCH schedule
            self.controller.send_tsch_schedules()
            # Wait for the network to settle
            self.controller.wait()
        # self.network.tsch_print()
        # print(f"user requirements: {self.controller.user_requirements}")
        self.link_normalized = 0.5
        obs, _, info = self.get_obs()
        # print(f"Info at reset: {info}")
        return obs, info

    def render(self, mode='console'):
        pass

    def close(self):
        pass

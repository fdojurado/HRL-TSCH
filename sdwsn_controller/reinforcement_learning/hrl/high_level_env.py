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
import types
import os
import random

from stable_baselines3 import PPO

from sdwsn_controller.reinforcement_learning.hrl import common
from sdwsn_controller.reinforcement_learning.hrl.add_link_env import AddLinkEnv
from sdwsn_controller.reinforcement_learning.hrl.remove_link_env import RemoveLinkEnv


SELF_PATH = os.path.dirname(os.path.abspath(__file__))
PRE_TRAINED_MODELS_PATH = os.path.normpath(
    os.path.join(SELF_PATH, "pre_trained"))
ADD_LINK_MODEL_PATH = os.path.normpath(
    os.path.join(PRE_TRAINED_MODELS_PATH, "sf_17", "add_link", "new_env", "add.zip"))
RM_LINK_MODEL_PATH = os.path.normpath(
    os.path.join(PRE_TRAINED_MODELS_PATH, "sf_17", "remove_link", "new_env", "remove.zip"))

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
            dst: int,
            env: object,
            model: object
    ) -> None:
        assert isinstance(action, int)
        assert isinstance(src, int)
        assert isinstance(dst, int)
        self.action = action
        self.src = src
        self.dst = dst
        self.env = env
        self.model = model


class HighLevelEnv(gym.Env):

    def __init__(
            self,
            controller: object,
            network: object,
            max_ch: int,
            max_sf: int,
            **kwargs
    ) -> None:
        super(HighLevelEnv, self).__init__()
        self.run_in_cooja = kwargs.get('run_in_cooja')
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
        print(f"nodes_prime_assignments: {self.nodes_prime_assignments}")
        # print(f"remove_link_models_dict: {self.remove_link_models_dict}")
        # Define the actions
        self.actions_dict = {}
        # Generate all possible pairs of positive integers a and b
        pairs = [(2, 1), (3, 2), (3, 1), (4, 3)]
        print(f"pairs: {pairs}")
        # Generate all possible actions
        counter = 0
        for action in list(action_types.__dict__.values()):
            for pair in pairs:
                env = None
                if (action == action_types.ADD_LINK):
                    env = AddLinkEnv(controller=self.controller,
                                     network=self.network,
                                     max_ch=self.max_ch,
                                     max_sf=self.max_sf,
                                     link_src=pair[0],
                                     link_dst=pair[1],
                                     run_in_cooja=self.run_in_cooja)
                    model = PPO.load(
                        ADD_LINK_MODEL_PATH, custom_objects={'action_space': env.action_space})
                if (action == action_types.RM_LINK):
                    env = RemoveLinkEnv(controller=self.controller,
                                        network=self.network,
                                        max_ch=self.max_ch,
                                        max_sf=self.max_sf,
                                        link_src=pair[0],
                                        link_dst=pair[1],
                                        run_in_cooja=self.run_in_cooja)
                    model = PPO.load(
                        RM_LINK_MODEL_PATH, custom_objects={'action_space': env.action_space})
                if env is not None:
                    self.actions_dict[counter] = Link(action=action,
                                                      src=pair[0], dst=pair[1],
                                                      env=env,
                                                      model=model)
                    counter += 1
        #  Add current TSCH schedule action
        # self.actions_dict[counter] = Link(action=action_types.CURRENT_TSCH_SCHEDULE,
        #                                   src=0, dst=0,
        #                                   env=None,
        #                                   model=None)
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
            (self.max_ch * self.max_sf)*(self.number_sensors+1)+6
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(self.n_observations, ), dtype=np.float32)

    def step(self, action: int):
        reward = 0
        done = False
        # Action type
        action_type = self.actions_dict[action].action
        # Link to be added or removed
        src = self.actions_dict[action].src
        dst = self.actions_dict[action].dst
        # Get the action node class
        src_node = self.network.nodes_get(src)
        dst_node = self.network.nodes_get(dst)
        # Get the action environment
        env = self.actions_dict[action].env
        # Get the action model
        model = self.actions_dict[action].model
        # print(
        #     f"action #: {action} action type: {action_type} src: {src} dst: {dst}")
        match action_type:
            case action_types.ADD_LINK:
                # Check if the link exist in the routing table,
                # otherwise we penalize
                if not self.network.routes_link_exist(src=src_node,
                                                      dst=dst_node):
                    # print(
                    #     f"link {src} -> {dst} does not exist in routing table")
                    reward -= 1
                    obs, _ = self.get_obs()
                    return obs, reward, True, {}
                # reward += 1
                # Before adding the link, we make sure that there exists
                # at least one available timeslot in schedule of src and dst
                ts_avail = common.get_timeslots_available(
                    src=src_node, dst=dst_node, max_sf=self.max_sf)
                if (not np.any(ts_avail)):
                    # print(
                    #     f"link {src} -> {dst} does not have available timeslots")
                    reward -= 1
                    obs, _ = self.get_obs()
                    return obs, reward, True, {}
                # reward += 1
                # print(f"adding link {src} -> {dst}")
                # self.controller.network.tsch_print()
                obs, _ = env.get_obs()
                # print(f"obs: {obs}, len: {obs.size}")
                action, _ = model.predict(obs, deterministic=True)
                # print(f"Action: {action}")
                action_obs, action_reward, action_done, action_info = env.step(
                    int(action))
                # print(
                #     f"Action -> obs: {action_obs}, reward: {action_reward} info: {action_info} done: {action_done}")
            case action_types.RM_LINK:
                # self.controller.network.tsch_print()
                # Before removing the link, we make sure that there exists
                # at least two available timeslots in schedule of src and dst
                if src_node.tsch_links_to_destination(dst_node.id) < 2:
                    # print(
                    #     f"link {src} -> {dst} does not have at least two available timeslots")
                    reward -= 1
                    obs, _ = self.get_obs()
                    return obs, reward, True, {}
                # reward += 2
                # print(f"removing link {src} -> {dst}")
                obs, _ = env.get_obs()
                # print(f"obs: {obs}, len: {obs.size}")
                action, _ = model.predict(obs, deterministic=True)
                # print(f"Action: {action}")
                action_obs, action_reward, action_done, action_info = env.step(
                    int(action))
                # print(
                #     f"Action -> obs: {action_obs}, reward: {action_reward} info: {action_info} done: {action_done}")
            # case action_types.CURRENT_TSCH_SCHEDULE:
            #     reward += 2
            #     # print("current TSCH schedule")
            #     # self.controller.network.tsch_print()
            #     if self.run_in_cooja:
            #         # print(f"run in cooja")
            #         # Send the entire TSCH schedule
            #         self.controller.send_tsch_schedules()
            #         # Wait for the network to settle
            #         self.controller.wait()
            #     _, action_reward = self.get_obs()
            #     action_info = {}
        # Get the new observations
        new_obs, _ = self.get_obs()
        # print(f" new reward: {reward_obs}, action reward: {action_reward}")
        reward = action_reward
        # print(
        #     f"obs: {new_obs}, len: {new_obs.size}, reward: {reward}, info: {action_info}, done: {action_done}")
        return new_obs, reward, False, action_info

    def get_obs(self):
        # Get routing matrix
        nodes_obs = common.get_obs_all_nodes(network=self.network,
                                             max_ch=self.max_ch,
                                             max_sf=self.max_sf,
                                             min_value=self.nodes_min,
                                             max_value=self.nodes_max,
                                             nodes_prime_assignments=self.nodes_prime_assignments)
        # print(f"routing_obs: {nodes_obs}")
        # Append the overall TSCH schedule occupation
        tsch_obs = common.get_tsch_schedules(
            network=self.network, max_ch=self.max_ch, max_sf=self.max_sf)
        obs = np.append(nodes_obs, tsch_obs)
        # Get user requirements
        user_req_obs = np.array(self.controller.user_requirements).flatten()
        # print(f"user_req_obs: {user_req_obs}")
        obs = np.append(obs, user_req_obs)
        # Get metrics
        # We now save the observations with reward None
        metrics = common.get_reward(controller=self.controller)
        # print(f"metrics: {metrics}")
        obs = np.append(obs, metrics['power_normalized'])
        obs = np.append(obs, metrics['delay_normalized'])
        obs = np.append(obs, metrics['pdr_mean'])
        return obs, metrics['reward']

    def reset(self):
        # print("resetting environment")
        # Select the routing protocol to run
        select_routing_protocol = random.choice(list(common.ROUTING_PROTOCOLS))
        # print(f"selected routing protocol: {select_routing_protocol}")
        # Set the routing protocol
        routing_protocol_class = common.ROUTING_PROTOCOLS[select_routing_protocol]
        # Reset the state of the environment to an initial state
        self.controller.router = routing_protocol_class(self.network)
        if not self.env_running:
            self.env_running = True
            self.controller.reset()
            self.controller.wait()
        # We get the network links, useful when calculating the routing
        G = self.controller.get_network_links()
        # Run the ShortestPath algorithm with the current links
        self.paths = self.controller.compute_routes(G)
        # Set the initial SF size, this has to be greater that the # sensors
        # We now set the TSCH schedules for the current routing
        self.controller.compute_tsch_schedule(
            self.paths, self.max_sf, num_links=3)
        # self.network.tsch_print()
        # We now set and save the user requirements
        if self.run_in_cooja:
            # We now set and save the user requirements
            self.controller.user_requirements = random.choice(
                common.user_requirements.ALL)
            # Send the entire routes
            self.controller.send_routes()
            # Send the entire TSCH schedule
            self.controller.send_tsch_schedules()
            # Wait for the network to settle
            self.controller.wait()
            # Get the observations
            obs, _ = self.get_obs()
            return obs
        obs, _ = self.get_obs()
        return obs

    def render(self, mode='console'):
        pass

    def close(self):
        pass

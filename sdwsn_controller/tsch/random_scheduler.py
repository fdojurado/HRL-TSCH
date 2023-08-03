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
from sdwsn_controller.reinforcement_learning.hrl import common
from sdwsn_controller.tsch.scheduler import TSCHScheduler
import random
from sdwsn_controller.tsch.schedule import cell_type
import logging
import numpy as np

logger = logging.getLogger(f'main.{__name__}')


class RandomScheduler(TSCHScheduler):
    def __init__(
            self,
            network
    ) -> None:
        self.__name = "Random TSCH Scheduler"
        super().__init__(
            network=network
        )

    @property
    def name(self):
        return self.__name

    def add_random_link(self, tx_node, rx_node, current_sf_size):
        # Random Tx link to RX if it is available
        ts = random.randint(0,
                            current_sf_size-1)
        ch = random.randint(0,
                            self.network.tsch_max_ch-1)
        # Let's first check whether this timeslot is already in
        # use in the schedule
        while ((not tx_node.tsch_timeslot_free(ts=ts)) or
               (not rx_node.tsch_timeslot_free(ts=ts)) or
               (not self.network.tsch_slot_free(ch=ch, ts=ts))):
            # logger.info(
            #     f"slot at ({ch},{ts}) already in use")
            ts = random.randint(0, current_sf_size-1)
            ch = random.randint(0,
                                self.network.tsch_max_ch-1)
        # We have found an empty timeslot
        # logger.info(
        #     f'empty slot ({ch},{ts}) found for {tx_node.id}-{rx_node.id}')
        # Schedule Tx
        tx_node.tsch_add_link(
            cell_type.UC_TX, ch=ch, ts=ts, dst=rx_node.id)
        # Schedule Rx
        rx_node.tsch_add_link(cell_type.UC_RX, ch=ch, ts=ts, dst=tx_node.id)

    def run(self, path, current_sf_size, **kwargs):
        # logger.info(f'running random scheduler for path {path} and \
        #              sf size {current_sf_size}')
        link = kwargs.get('link', None)
        nums_links = kwargs.get('num_links', 1)
        links_added = []
        self.network.tsch_clear()
        self.network.tsch_slotframe_size = current_sf_size
        # Schedule all the base links
        for _, p in path.items():
            if (len(p) >= 2):
                for i in range(len(p)-1):
                    if ((p[i], p[i+1]) not in links_added):
                        links_added.append((p[i], p[i+1]))
                        # Tx node
                        tx_node = self.network.nodes_add(p[i])
                        # Rx node
                        rx_node = self.network.nodes_add(p[i+1])
                        # logger.info(f'link {tx_node.id}-{rx_node.id}')
                        self.add_random_link(
                            tx_node=tx_node, rx_node=rx_node, current_sf_size=current_sf_size)

        # Add redundant links for a specific link
        if link is not None:
            tx_node = self.network.nodes_add(link[0])
            rx_node = self.network.nodes_add(link[1])
            if nums_links > 1:
                for _ in range(nums_links-1):
                    self.add_random_link(
                        tx_node=tx_node, rx_node=rx_node, current_sf_size=current_sf_size)

        # Schedule all the redundant links
        links_added = []
        for _, p in path.items():
            if (len(p) >= 2):
                for i in range(len(p)-1):
                    if ((p[i], p[i+1]) not in links_added):
                        links_added.append((p[i], p[i+1]))
                        # Redundant link variable
                        redundant_link = 0
                        # Tx node
                        tx_node = self.network.nodes_add(p[i])
                        # Rx node
                        rx_node = self.network.nodes_add(p[i+1])
                        if link == (tx_node.id, rx_node.id):
                            continue
                        # logger.info(f'link {tx_node.id}-{rx_node.id}')
                        # if link is not None:
                        #     if link == (tx_node.id, rx_node.id):
                        #         if nums_links > 1:
                        #             for _ in range(nums_links-1):
                        #                 self.add_random_link(
                        #                     tx_node=tx_node, rx_node=rx_node, current_sf_size=current_sf_size)
                        #     else:
                        #         rand_number = random.uniform(0, 1)
                        #         while (rand_number < 0.8 and
                        #                redundant_link < nums_links-1):
                        #             # print("adding a redundant link")
                        #             redundant_link += 1
                        #             self.add_random_link(
                        #                 tx_node=tx_node, rx_node=rx_node, current_sf_size=current_sf_size)
                        #             rand_number = random.uniform(0, 1)
                        # else:
                        rand_number = random.uniform(0, 1)
                        # Are there any timeslots left?
                        ts_avail = common.get_timeslots_available(
                            src=tx_node, dst=rx_node, max_sf=current_sf_size)
                        # Are there any cell free in the network
                        cell_avail = self.network.tsch_timeslot_available_network_array()
                        # logically AND both conditions
                        ts_avail = ts_avail & cell_avail
                        while (rand_number < 0.8 and
                                redundant_link < nums_links and
                                np.any(ts_avail)):
                            redundant_link += 1
                            self.add_random_link(
                                tx_node=tx_node, rx_node=rx_node, current_sf_size=current_sf_size)
                            rand_number = random.uniform(0, 1)
                            ts_avail = common.get_timeslots_available(
                                src=tx_node, dst=rx_node, max_sf=current_sf_size)
                            cell_avail = self.network.tsch_timeslot_available_network_array()
                            ts_avail = ts_avail & cell_avail
                            # cell_avail = self.network.tsch_timeslot_available_network()
        # self.network.tsch_print()

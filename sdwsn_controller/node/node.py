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

import logging
import numpy as np

from sdwsn_controller.neighbors.neighbor import NeighborTable, Neighbor
from sdwsn_controller.tsch.schedule import TSCHScheduleTable, TSCHSchedule
from sdwsn_controller.performance_metrics.energy import EnergySamples
from sdwsn_controller.performance_metrics.delay import DelaySamples
from sdwsn_controller.performance_metrics.pdr import PDRSamples
from sdwsn_controller.routing.route import RoutingTable, Route
from sdwsn_controller.statistics.stats import Stats

from typing import Optional

from sdwsn_controller.tsch.schedule import cell_type

logger = logging.getLogger(f'main.{__name__}')


class Node():
    def __init__(
        self,
        id,
        sid: str | None,
        cycle_seq: int = 0,
        rank: int = 255,
    ) -> None:
        assert isinstance(id, int), "node ID must be a integer"
        assert id >= 0, "node ID must be positive"
        self.id = id
        if sid is None:
            self.sid = str(id) + ".0"
        else:
            self.sid = sid
        self.neighbors = NeighborTable(self)
        self.tsch_schedules = TSCHScheduleTable(self)
        self.routes = RoutingTable(self)
        self.energy = EnergySamples(self)
        self.delay = DelaySamples(self)
        self.pdr = PDRSamples(self)
        self.rank = rank
        self.cycle_seq = cycle_seq
        self.stats = Stats()
        self.reset_stats()

    # ---------------------------------------------------------------------------
    def stats_inc_num_rcv_packets(self):
        self.stats.inc_num_rcv_packets()

    def stats_inc_num_rcv_bytes(self, num_bytes):
        self.stats.inc_num_rcv_bytes(num_bytes)

    def stats_inc_num_na_packets(self):
        self.stats.inc_num_na_packets()

    def stats_inc_num_na_bytes(self, num_bytes):
        self.stats.inc_num_na_bytes(num_bytes)

    def stats_inc_num_data_packets(self):
        self.stats.inc_num_data_packets()

    def stats_inc_num_data_bytes(self, num_bytes):
        self.stats.inc_num_data_bytes(num_bytes)

    def stats_inc_num_forwarded_packets(self):
        self.stats.inc_num_forwarded_packets()

    def stats_inc_num_forwarded_bytes(self, num_bytes):
        self.stats.inc_num_forwarded_bytes(num_bytes)

    def stats_num_rcv_packets(self):
        return self.stats.num_rcv_packets

    def stats_num_na_packets(self):
        return self.stats.num_na_packets

    def stats_num_data_packets(self):
        return self.stats.num_data_packets

    def stats_num_forwarded_packets(self):
        return self.stats.num_forwarded_packets

    def stats_num_na_bytes(self):
        return self.stats.num_na_bytes

    def stats_num_data_bytes(self):
        return self.stats.num_data_bytes

    def stats_num_forwarded_bytes(self):
        return self.stats.num_forwarded_bytes

    def stats_num_rcv_bytes(self):
        return self.stats.num_rcv_bytes

    def stats_clear(self):
        self.stats.clear()

    def stats_print(self):
        logger.info(f"Node {self.id} stats:")
        logger.info(
            f"  Number of received packets: {self.stats_num_rcv_packets()}")
        logger.info(f"  Number of NA packets: {self.stats_num_na_packets()}")
        logger.info(
            f"  Number of data packets: {self.stats_num_data_packets()}")
        logger.info(
            f"  Number of forwarded packets: {self.stats_num_forwarded_packets()}")

    # ---------------------------------------------------------------------------

    def neighbors_get(self):
        return self.neighbors.neighbors

    def neighbor_add(self, neighbor_id, rssi, etx) -> Neighbor:
        return self.neighbors.add_neighbor(
            neighbor_id=neighbor_id, rssi=rssi, etx=etx)

    def neighbor_print(self):
        self.neighbors.print()

    def neighbors_len(self):
        return self.neighbors.size()

    # ---------------------------------------------------------------------------

    def energy_add(self, seq, energy):
        energy = self.energy.add_sample(
            seq=seq, energy=energy)
        return energy

    def energy_print(self):
        self.energy.print()

    def energy_get_last(self):
        return self.energy.get_sample_last()

    def energy_register_callback(self, callback):
        self.energy.register_callback(callback=callback)

    def energy_clear(self):
        self.energy.clear()

    # ---------------------------------------------------------------------------

    def delay_add(self, seq, delay, time_at_tx: Optional[int] = None):
        delay = self.delay.add_sample(
            seq=seq, delay=delay, time_at_tx=time_at_tx)
        return delay

    def delay_update_time_at_rx(self, seq, time_at_rx: int):
        self.delay.update_time_at_rx(seq=seq, time_at_rx=time_at_rx)

    def delay_print(self):
        self.delay.print()

    def delay_get_average(self):
        return self.delay.get_average()

    def delay_get_worst_case(self) -> int:
        return self.delay.get_worst_case()

    def delay_get_average_worst_case(self, num_samples: int = 1) -> int:
        return self.delay.get_average_worst_case(num_samples=num_samples)

    def delay_register_callback(self, callback):
        self.delay.register_callback(callback=callback)

    def delay_clear(self):
        self.delay.clear()

    def delay_probability_packet_generation(self, sf_size: int) -> float:
        return 1/sf_size

    def delay_probability_distribution(self, sf_size: int) -> float:
        #  Sum of probabilities of all delays for the worst case scenario
        worst_case_delay = self.delay_worst_case(sf_size=sf_size)
        prob_pkt_generation = self.delay_probability_packet_generation(
            sf_size=sf_size)
        # print(f"Worst case delay: {worst_case_delay}")
        sum_prob = 0
        for i in range(worst_case_delay):
            prob = prob_pkt_generation * (sf_size - i)
            # print(f"Probability of delay {i}: {prob}")
            sum_prob += prob
        # print(f"Sum of probabilities: {sum_prob}")
        return sum_prob

    def delay_worst_case(self, sf_size: int) -> int:
        # The worst case delay at packet generation
        # is the maximum number of timeslots between redundant transmissions
        # if exists, or the number of timeslots in the slotframe
        # if there are no redundant transmissions
        return self.tsch_max_timeslots_between_redundant_transmissions(sf_size=sf_size)

    # ---------------------------------------------------------------------------

    def pdr_add(self, seq):
        delay = self.pdr.add_sample(seq=seq)
        return delay

    def pdr_print(self):
        self.pdr.print()

    def pdr_get_average(self):
        return self.pdr.get_average()

    def pdr_register_callback(self, callback):
        self.pdr.register_callback(callback=callback)

    def pdr_clear(self):
        self.pdr.clear()

    # ---------------------------------------------------------------------------

    def route_add(self, dst_id, nexthop_id):
        return self.routes.add_route(destination_id=dst_id, nexthop_id=nexthop_id)

    def route_print(self):
        self.routes.print()

    def route_clear(self):
        self.routes.clear()

    def routes_get(self):
        return self.routes.routes

    # Get route to destination dst_id
    def route_get_dst(self, dst_id: int) -> Route | None:
        return self.routes.get_route(destination_id=dst_id)

    # ---------------------------------------------------------------------------

    def tsch_print(self):
        self.tsch_schedules.print()

    def tsch_add_link(self, schedule_type, ch, ts, dst=None):
        return self.tsch_schedules.add_tsch_schedule(
            schedule_type=schedule_type, ch=ch, ts=ts, dst=dst)

    def tsch_remove_link(self, ch, ts):
        return self.tsch_schedules.remove_tsch_schedule(
            ch=ch, ts=ts)

    def tsch_get(self):
        return self.tsch_schedules.tsch_schedules

    def tsch_get_all_rx(self) -> list[TSCHSchedule]:
        return self.tsch_schedules.get_all_rx()

    def tsch_get_all_tx(self) -> list[TSCHSchedule]:
        return self.tsch_schedules.get_all_tx()

    def tsch_get_num_tx(self) -> int:
        return self.tsch_schedules.get_num_tx()

    def tsch_get_num_rx(self) -> int:
        return self.tsch_schedules.get_num_rx()

    def tsch_last_ts(self):
        return self.tsch_schedules.last_ts

    def tsch_last_ch(self):
        return self.tsch_schedules.last_ch

    def tsch_link_at(self, ch: int, ts: int) -> TSCHSchedule | None:
        return self.tsch_schedules.get_schedule(ch=ch, ts=ts)

    def tsch_link_exists(self, dst_id) -> bool:
        return self.tsch_schedules.get_destination(dst_id=dst_id)

    def tsch_links_to_destination(self, dst_id: int) -> int:
        return self.tsch_schedules.get_number_of_links_to(dst_id=dst_id)

    def tsch_timeslot_free(self, ts) -> bool:
        return self.tsch_schedules.timeslot_free(ts)

    def tsch_channel_free(self, ch: int) -> bool:
        return self.tsch_schedules.channel_free(ch)

    def tsch_timeslots_available(self, sf: int) -> np.ndarray:
        return self.tsch_schedules.timeslots_available(sf_size=sf)

    def tsch_clear(self):
        self.tsch_schedules.clear()

    # Calculate the capacity of the node
    def tsch_capacity(self, sf_size: int) -> float:
        # The capacity of a node is the number of timeslots available
        # divided by the number of timeslots in the slotframe
        timeslots_available_list = self.tsch_timeslots_available(sf=sf_size)
        print(f"Timeslots available: {timeslots_available_list}")
        timeslots_available = np.count_nonzero(timeslots_available_list)
        return timeslots_available / sf_size

    # Get the number of timeslots and the timeslot from the current timeslot to
    # the next scheduled transmission. Return both values in a tuple
    def tsch_timeslots_to_next_transmission(self, current_ts: int,
                                            sf_size: int) -> tuple[int, int]:
        schedule = self.tsch_schedules.get_all_tx()
        # Lets only get the timeslots
        timeslots = []
        for s in schedule:
            timeslots.append(s.ts)
        # print(f"Timeslots: {timeslots}")
        if len(timeslots) == 0:
            return 0
        timeslots.sort()
        min = 1000000
        ts_min = 0
        for ts in timeslots:
            diff = ts - current_ts
            if diff < 0:
                diff += sf_size
            if diff < min:
                min = diff
                ts_min = ts
        return (min, ts_min)

    # Get the maximum number of timeslots between redundant transmissions
    # if exists, or the number of timeslots in the slotframe
    # if there are no redundant transmissions
    def tsch_max_timeslots_between_redundant_transmissions(self, sf_size: int) -> int:
        timeslots = []
        for schedule in self.tsch_schedules.tsch_schedules.values():
            if schedule.schedule_type == cell_type.UC_TX:
                timeslots.append(schedule.ts)
        # Order the timeslots
        timeslots.sort()
        # print(f"Timeslots: {timeslots}, size {len(timeslots)}")
        if len(timeslots) < 2:
            return sf_size
        max_timeslots = 0
        for i in range(len(timeslots)):
            if i == 0:
                diff = timeslots[i] - timeslots[-1] + sf_size
            else:
                diff = timeslots[i] - timeslots[i-1]
            if diff > max_timeslots:
                max_timeslots = diff
        # print(
        #     f"Max timeslots between redundant transmissions: {max_timeslots}")
        return max_timeslots

    # ---------------------------------------------------------------------------

    def clear(self):
        self.neighbors.clear()
        self.tsch_schedules.clear()
        self.routes.clear()
        self.energy.clear()
        self.delay.clear()
        self.pdr.clear()
        self.stats_clear()

    def performance_metrics_clear(self):
        self.energy_clear()
        self.delay_clear()
        self.pdr_clear()
        self.stats_clear()

    def reset_stats(self):
        self.tsch_pkt_sent = 0
        self.routing_pkt_sent = 0
        self.na_rcv = 0

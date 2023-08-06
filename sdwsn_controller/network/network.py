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
from typing import Dict, Tuple, Optional, List, Any, Callable

import time
import logging
import threading
import numpy as np
import pandas as pd
import networkx as nx
from rich.table import Table
from rich.progress import Progress

from sdwsn_controller.common import common
from sdwsn_controller.node.node import Node
from sdwsn_controller.packet.packet import Cell_Packet_Payload, RA_Packet_Payload
from sdwsn_controller.packet.packet_dissector import PacketDissector
from sdwsn_controller.tsch.schedule import TSCHSchedule
from sdwsn_controller.tsch.schedule import cell_type


logger = logging.getLogger(f'main.{__name__}')


class Network:
    def __init__(
        self,
        config: Any,
        socket: Any
    ) -> None:
        processing_window = config.network.processing_window
        tsch_max_ch = config.tsch.max_channel
        tsch_max_sf = config.tsch.max_slotframe
        self.slot_duration = config.tsch.slot_duration
        self.data_period = config.network.data_period
        self.na_period = config.network.na_period
        self.nodes: Dict[int, Node] = {}
        self.max_node_id: int = 0
        self.socket: Any = socket
        self.packet_dissector: PacketDissector = PacketDissector(
            network=self,
            config=config
        )
        self.network_running: bool = False
        self.processing_window: int = processing_window
        self.read_socket_thread: Optional[threading.Thread] = None
        self.tsch_slotframe_size: int = 0
        self.tsch_max_ch: int = tsch_max_ch
        self.tsch_max_sf: int = tsch_max_sf
        self.routing_graph: Optional[nx.DiGraph] = None
        self.name: str = "Cooja network"
        self.__timeout: float = 1.2
        self.energy_callback: Optional[Callable] = None
        self.delay_callback: Optional[Callable] = None
        self.pdr_callback: Optional[Callable] = None
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats_tsch_pkt_sent: int = 0
        self.stats_routing_pkt_sent: int = 0
        self.stats_na_rcv: int = 0
        self.stats_data_rcv: int = 0

    def nodes_clear(self) -> None:
        self.nodes = {}

    def nodes_size(self) -> int:
        return len(self.nodes)

    def nodes_get(self, id: int) -> Optional[Node]:
        return self.nodes.get(id)

    # Get the number of nodes excluding node id 0
    def nodes_count(self) -> int:
        return len(self.nodes) - 1

    def nodes_add(
        self,
        id: int,
        sid: Optional[int] = None,
        cycle_seq: Optional[int] = None,
        rank: Optional[int] = None
    ) -> Node:
        node = self.nodes_get(id)
        if node is not None:
            logger.debug(f"Node ID {id} already exists.")
            if rank is not None:
                node.rank = rank
            if cycle_seq is not None:
                node.cycle_seq = cycle_seq
            return node
        node = Node(id, sid=sid, rank=rank, cycle_seq=cycle_seq)
        if self.energy_callback:
            node.energy_register_callback(callback=self.energy_callback)
        if self.delay_callback:
            node.delay_register_callback(callback=self.delay_callback)
        if self.pdr_callback:
            node.pdr_register_callback(callback=self.pdr_callback)
        self.nodes[id] = node
        if id > self.max_node_id:
            self.max_node_id = id
        return node

    def nodes_print(self) -> None:
        for node in self.nodes.values():
            node.neighbor_print()
            node.tsch_print()
            node.route_print()
            node.energy_print()
            node.delay_print()
            node.pdr_print()

    def nodes_last_rank(self) -> int:
        last_rank = 0
        for node in self.nodes.values():
            if node.rank > last_rank:
                last_rank = node.rank
        return last_rank

    def nodes_performance_metrics_clear(self) -> None:
        for node in self.nodes.values():
            node.performance_metrics_clear()

    # ---------------------------------------------------------------------------
    def nodes_stats_increment(self, node_id: int, stat: str,
                              bytes: Optional[int] = None) -> None:
        node = self.nodes_add(node_id)
        if stat == 'num_rcv_packets':
            node.stats_inc_num_rcv_packets()
            assert bytes is not None
            node.stats_inc_num_rcv_bytes(bytes)
        elif stat == 'num_na_packets':
            node.stats_inc_num_na_packets()
        elif stat == 'num_data_packets':
            node.stats_inc_num_data_packets()
        elif stat == 'num_forwarded_packets':
            # Increment forwarded packets for all parents of node_id
            network_children = self.nodes_children()
            if network_children is None:
                return
            for node_id, children in network_children.items():
                if node.id in children:
                    parent = self.nodes_get(node_id)
                    parent.stats_inc_num_forwarded_packets()
                    parent.stats_inc_num_forwarded_bytes(bytes)
        elif stat == 'num_na_bytes':
            assert bytes is not None
            node.stats_inc_num_na_bytes(bytes)
        elif stat == 'num_data_bytes':
            assert bytes is not None
            node.stats_inc_num_data_bytes(bytes)
        else:
            logger.warning(f'Unknown stat {stat}')

    def nodes_stats_reset(self) -> None:
        for node in self.nodes.values():
            node.stats_clear()

    def nodes_stats_print(self) -> None:
        table = Table(title="Network nodes stats")

        table.add_column("Node", justify="center", style="cyan")
        table.add_column("num_rcv_packets", justify="center", style="magenta")
        table.add_column("num_rcv_bytes", justify="center", style="magenta")
        table.add_column("num_na_packets", justify="center", style="green")
        table.add_column("num_na_bytes", justify="center", style="green")
        table.add_column("num_data_packets", justify="center", style="yellow")
        table.add_column("num_data_bytes", justify="center", style="yellow")
        table.add_column("num_forwarded_packets",
                         justify="center", style="yellow")
        table.add_column("num_forwarded_bytes",
                         justify="center", style="yellow")

        for node in self.nodes.values():
            if node.id > 1:
                table.add_row(
                    node.sid,
                    str(node.stats_num_rcv_packets()),
                    str(node.stats_num_rcv_bytes()),
                    str(node.stats_num_na_packets()),
                    str(node.stats_num_na_bytes()),
                    str(node.stats_num_data_packets()),
                    str(node.stats_num_data_bytes()),
                    str(node.stats_num_forwarded_packets()),
                    str(node.stats_num_forwarded_bytes())
                )

        logger.info(f"Network nodes stats\n{common.log_table(table)}")

    # ---------------------------------------------------------------------------
    # Based on the routing DiGraph, we calculate the number of children
    # of each node
    def nodes_children(self) -> Dict[int, int]:
        # print('Calculating children')
        children = {}
        # Lets create a new graph from the edges of the routing graph
        # and the nodes of the routing graph
        G = nx.DiGraph()
        if self.routing_graph is None:
            return None
        for edge in self.routing_graph.edges:
            G.add_edge(edge[0], edge[1])
        # print(f'G2 edges: {G.edges} nodes: {G.nodes}')
        for node in G.nodes:
            children[node] = list(nx.dfs_preorder_nodes(G, node))[1:]
            # print(f'Node {node} has {children[node]} children')
        return children

    # Get parent of node
    def node_parent(self, node: Node) -> Node:
        for node_id, children in self.nodes_children().items():
            if node.id in children:
                return self.nodes_get(node_id)
        return None

    def nodes_congestion_probability(self) -> Dict[int, float]:
        list_flows = self.nodes_children()
        # print(f'List flows: {list_flows}')
        congestion_probability = {}
        for node in self.nodes.values():
            if node.id > 1:
                flow = len(list_flows[node.id])
                prob_flow = flow / self.nodes_count()
                # Nodes Tx slots
                tx_slots = node.tsch_get_num_tx()
                prob_congestion = prob_flow / tx_slots
                # print(
                #     f'Node {node.id} has {flow} flows and {tx_slots} Tx slots')
                congestion_probability[node.id] = prob_congestion
                # print(
                #     f'Node {node.id} has congestion probability {prob_congestion}')
        return congestion_probability

    def nodes_congestion_sink(self, node: Node) -> float:
        list_flows = self.nodes_children()
        sink = self.nodes_get(1)
        flow = len(list_flows[sink.id])
        prob_flow = flow / self.nodes_count()
        rx_slots = sink.tsch_get_all_rx()
        # for slot in rx_slots:
        #     print(
        #         f'Schedule type: {slot.schedule_type}, dst_id: {slot.dst_id}, ch: {slot.ch}, ts: {slot.ts}')
        count = 0
        for slot in rx_slots:
            if slot.dst_id == node.id:
                count += 1
        # print(f'Sink has {count} Rx slots to {node.id}')
        prob_congestion = prob_flow / count
        # print(f'Sink has congestion probability {prob_congestion}')
        return prob_congestion
    # ---------------------------------------------------------------------------

    def routes_clear(self) -> None:
        for node in self.nodes.values():
            node.route_clear()

    def routes_print(self) -> None:
        table = Table(title="Network routing table")

        table.add_column("Source", justify="center",
                         style="cyan", no_wrap=True)
        table.add_column("Destination", justify="center", style="magenta")
        table.add_column("Via", justify="left", style="green")
        for node in self.nodes.values():
            for route in node.routes_get().values():
                dst_id = self.nodes_get(route.dst_id).sid
                nxt_hop = self.nodes_get(route.nexthop_id).sid
                table.add_row(node.sid, dst_id, nxt_hop)

        logger.debug(f"Network routing table\n{common.log_table(table)}")

    # Get the current routes in the network as a list of tuples
    # (src, via)
    def routes_links(self) -> List[Tuple[int, int]]:
        routes = []
        for node in self.nodes.values():
            for route in node.routes_get().values():
                routes.append((node.id, route.nexthop_id))
        return routes  # List of tuples (src, via)

    def routes_get(self) -> dict:
        routes = {}
        for node in self.nodes.values():
            routes[node] = node.routes_get()
        return routes

    def routes_get_paths_by_depth(self) -> Dict[int, List[List[Node]]]:
        """
        This function returns a dictionary with the paths from all nodes to the
        sink node. The key of the dictionary is the depth of the path.

        Returns:
            Dict[int, List[List[Node]]]: A dictionary with the paths from all
            nodes to the sink node. The key of the dictionary is the depth of
            the path.
        """
        paths = {}
        for node in self.nodes.values():
            if node.id >= 1:
                path = self.routes_get_path(node, self.nodes_get(0))
                depth = len(path)-1
                if depth not in paths:
                    paths[depth] = []
                if node not in paths[depth]:
                    paths[depth].append(node)
        return paths

    # Get path from src to dst
    def routes_get_path(self, src: Node, dst: Node) -> List[Node]:
        path = []
        while src is not None:
            path.append(src)
            if src.id == dst.id:
                break
            nxt_hop = src.route_get_dst(dst_id=dst.id)
            if nxt_hop is None:
                break
            src = self.nodes_get(nxt_hop.nexthop_id)
        return path

    def routes_link_exist(self, src: Node, dst: Node) -> bool:
        routes_array = []
        for node, routes in self.routes_get().items():
            for route in routes.values():
                route_pair = (
                    node.id, self.nodes_get(route.nexthop_id).id)
                routes_array.append(route_pair)
        return True if (src.id, dst.id) in routes_array else False

    def routes_sendall(self):
        logger.debug('Sending all routes')
        sent = 0
        num_pkts = 0
        payload = None
        for node, routes in self.routes_get().items():
            for route in routes.values():
                src = node.sid
                dst = self.nodes_get(route.dst_id).sid
                via = self.nodes_get(route.nexthop_id).sid
                route_pkt = RA_Packet_Payload(
                    dst=dst, src=src, via=via, payload=payload)
                routed_pkt = route_pkt.pack()
                if len(routed_pkt) > 80:
                    num_pkts += 1
                    logger.debug(
                        f'Sending routing packet {num_pkts} with {len(routed_pkt)} bytes')
                    # We send the current payload
                    if self.send_routing_packet(routed_pkt):
                        sent += 1
                    payload = None
                else:
                    # Append the packet to the payload
                    payload = routed_pkt
        # Send the remaining payload if there is one
        if payload:
            num_pkts += 1
            logger.debug(
                f'Sending routing packet {num_pkts} with {len(payload)} bytes')
            if self.send_routing_packet(payload):
                sent += 1
        # Update stats
        self.stats_routing_pkt_sent += num_pkts
        return sent == num_pkts

    def send_routing_packet(self, payload):
        packed_data, serial_pkt = common.routing_build_pkt(
            payload, self.cycle_sequence_increase())
        # Send NC packet
        return self.reliable_send(packed_data, serial_pkt.reserved0+1)

    # ---------------------------------------------------------------------------
    def cycle_sequence(self) -> int:
        return self.packet_dissector.cycle_sequence

    def cycle_sequence_increase(self) -> int:
        cycle_seq = self.cycle_sequence() + 1
        self.packet_dissector.cycle_sequence = cycle_seq
        # Clear the sequence
        self.packet_dissector.sequence = 0
        self.nodes_performance_metrics_clear()
        return cycle_seq
    # ---------------------------------------------------------------------------

    def tsch_link_exists(self, tx, rx) -> bool:
        return tx.tsch_link_exists(rx.id)

    def tsch_timeslot_free(self, ts: int) -> bool:
        for node in self.nodes.values():
            if not node.tsch_timeslot_free(ts):
                return False
        return True

    def tsch_slot_free(self, ch: int, ts: int) -> bool:
        for node in self.nodes.values():
            if node.tsch_link_at(ch=ch, ts=ts) is not None:
                return False
        return True

    def tsch_timeslot_available_network(self) -> bool:
        timeslot_free = [True] * self.tsch_max_sf
        for node in self.nodes.values():
            for sch in node.tsch_get().values():
                timeslot_free[sch.ts] = False
        return any(timeslot_free)

    # Return an boolean array with timeslot as index that
    # shows true if there is a free channel in the timeslot
    def tsch_timeslot_available_network_array(self) -> np.ndarray:
        # Max number of channels
        channels = self.tsch_max_ch
        # Create a dictionary with the timeslots as keys for each channel
        timeslots = {}
        for ch in range(channels):
            timeslots[ch] = [True] * self.tsch_max_sf
        # Iterate over all nodes
        for node in self.nodes.values():
            # Iterate over all schedules
            for sch in node.tsch_get().values():
                # Set the timeslot to false
                timeslots[sch.ch][sch.ts] = False
        # Create an numpy array with the timeslots
        timeslots_array = np.array([False] * self.tsch_max_sf)
        # Logical OR over all channels
        for ts in range(self.tsch_max_sf):
            for ch in range(channels):
                timeslots_array[ts] = timeslots_array[ts] or timeslots[ch][ts]
        return timeslots_array

    def tsch_last_ts(self) -> int:
        last_ts = 0
        for node in self.nodes.values():
            last_ts = max(last_ts, node.tsch_last_ts())
        return last_ts

    def tsch_last_ch(self) -> int:
        last_ch = 0
        for node in self.nodes.values():
            last_ch = max(last_ch, node.tsch_last_ch())
        return last_ch

    # Get the number of Tx slots in the network
    def tsch_num_tx_slots(self) -> int:
        num_tx_slots = 0
        for node in self.nodes.values():
            # Exclude node ids 0 and 1
            if node.id > 1:
                num_tx_slots += node.tsch_get_num_tx()
        return num_tx_slots

    # Get the number of Rx slots in the network
    def tsch_num_rx_slots(self) -> int:
        num_rx_slots = 0
        for node in self.nodes.values():
            # Exclude node ids 0 and 1
            if node.id > 1:
                num_rx_slots += node.tsch_get_num_rx()
        return num_rx_slots

    def tsch_print(self, format_row: bool = True, df: pd.DataFrame = None) -> None:

        if format_row:
            # Create a pandas dataframe
            if df is None:
                df = self.tsch_schedule_df()
            table = Table(
                title=f"TSCH network schedules (Row -> Channels, Columns -> \
                    Timeoffsets) - Current SF size: {self.tsch_slotframe_size}",
                show_lines=True)
        else:
            # Create a pandas dataframe
            if df is None:
                df = self.tsch_schedule_df(row=False)
            table = Table(
                title=f"TSCH network schedules (Row -> Timeoffsets, Columns -> \
                Channels) - Current SF size: {self.tsch_slotframe_size}",
                show_lines=True)

        show_index = True

        index_name = ''

        if show_index:
            index_name = str(index_name) if index_name else ""
            table.add_column(index_name)

        for column in df.columns:
            table.add_column(str(column), justify="center")

        for index, value_list in enumerate(df.values.tolist()):
            row: List[str] = [str(index)] if show_index else []
            row += [str(x) for x in value_list]
            table.add_row(*row)

        logger.info(f"TSCH schedules table grid\n{common.log_table(table)}")

    def tsch_schedule_df(self, row: bool = True) -> pd.DataFrame:
        # Get the last active timeslot and channel
        max_columns = self.tsch_max_sf-1
        max_rows = self.tsch_max_ch-1
        # Create a pandas dataframe
        if row:
            df = pd.DataFrame(index=range(max_rows+1),
                              columns=range(max_columns+1), dtype=str)
        else:
            df = pd.DataFrame(index=range(max_columns+1),
                              columns=range(max_rows+1), dtype=str)
        df.fillna('', inplace=True)
        for node in self.nodes.values():
            for sch in node.tsch_get().values():
                if sch.schedule_type == 1:
                    dst_id = sch.dst_id
                    dst = self.nodes_get(dst_id).sid
                    if row:
                        df.iloc[sch.ch, sch.ts] += f"({node.sid}-{dst})"
                    else:
                        df.iloc[sch.ts, sch.ch] += f"({node.sid}-{dst})"
        df.fillna('-', inplace=True)
        return df

    def tsch_throughput_max_tx_pkts(self) -> Dict[int, float]:
        """
        Calculate the maximum throughput, in pkts/sec, of each node in the
        network by considering the number of Tx slots of each node.

        Returns:
            Dict[int, float]: Dictionary with the maximum throughput
            of each node.
        """
        throughput = {}
        # Calculate the throughput in pkts per second using the
        # slotframe size variable
        slotframes_per_sec = 1 / \
            (self.tsch_slotframe_size*self.slot_duration*10**(-3))
        for node in self.nodes.values():
            if node.id == 1:
                # num_rx_slots = node.tsch_get_num_rx()
                throughput[node.id] = self.tsch_slotframe_size * \
                    slotframes_per_sec
            else:
                num_tx_slots = node.tsch_get_num_tx()
                throughput[node.id] = num_tx_slots * \
                    slotframes_per_sec
        return throughput

    def tsch_throughput_max_rx_pkts(self, node: Node) -> float:
        """
        Calculate the maximum throughput, in pkts/sec, of a node in the
        network by considering the number of Rx slots of the node.

        Args:
            node (Node): Node

        Returns:
            float: Maximum throughput of the node in pkts/sec.
        """
        throughput = {}
        # Get the number of rx slots per dst_id
        num_rx_slots_per_dst = {}
        for slot in node.tsch_get_all_rx():
            if slot.dst_id not in num_rx_slots_per_dst:
                num_rx_slots_per_dst[slot.dst_id] = 0
            num_rx_slots_per_dst[slot.dst_id] += 1
        # Calculate the throughput for each dst_id
        for dst_id, num_rx_slots in num_rx_slots_per_dst.items():
            # Calculate the throughput in pkts per second using the
            slotframes_per_sec = 1 / \
                (self.tsch_slotframe_size*self.slot_duration*10**(-3))
            throughput[dst_id] = num_rx_slots * \
                slotframes_per_sec
        return throughput

    def tsch_delay_path(self, src: Node, dst: Node,
                        root_ts: int = 0) -> int:
        """
        Get the delay of the path from src to dst in the TSCH schedule.

        Args:
            src (Node): Source
            dst (Node): Destination
            root_ts (int, optional): Root timeslot. Defaults to 0.

        Returns:
            int: The number of timeslots of the path from src to dst in the TSCH schedule.
        """
        # Routing paths
        paths = self.routes_get_path(src, dst)
        routing_tuples = [(paths[i], paths[i+1])
                          for i in range(len(paths) - 1)]
        # TSCH paths
        closest_tx_slot = []
        for link in routing_tuples:
            destination = link[1]
            if destination.id == dst.id:
                closest_tx_slot.append(0)
                continue
            rx_slots = destination.tsch_get_all_tx()
            tuple_timeslot = self.tsch_get_closet_timeslot(
                root_ts, rx_slots)
            closest_tx_slot.append(tuple_timeslot[0])
            root_ts = tuple_timeslot[1]
        sum_closest_tx_slot = sum(closest_tx_slot)
        return sum_closest_tx_slot

    def tsch_get_closet_timeslot(self, tx_slot: int,
                                 rx_slots: List[TSCHSchedule]) -> tuple:
        min_timeslot = 100000
        timeslot = 0
        for rx_slot in rx_slots:
            diff = rx_slot.ts - tx_slot
            if diff < 0:
                diff = diff + \
                    self.tsch_slotframe_size
            if diff < min_timeslot:
                min_timeslot = diff
                timeslot = rx_slot.ts
        if min_timeslot == 100000:
            min_timeslot = 0
        tuple_timeslot = (min_timeslot, timeslot)
        return tuple_timeslot

    def tsch_clear(self):
        for node in self.nodes.values():
            node.tsch_clear()

    def tsch_network_schedule_check(self) -> bool:
        """
        Check if the network schedule is valid.

        Returns:
            bool: True if the network schedule is valid, False otherwise.
        """
        # Get the last active timeslot and channel
        max_columns = self.tsch_max_sf
        max_rows = self.tsch_max_ch
        # Create an empty array
        tsch_schedules_array = np.empty((max_rows, max_columns), dtype=object)
        for i in range(max_rows):
            for j in range(max_columns):
                tsch_schedules_array[i, j] = []
        for node in self.nodes.values():
            for sch in node.tsch_get().values():
                if sch.schedule_type == 1:
                    dst_id = sch.dst_id
                    tsch_schedules_array[sch.ch, sch.ts].append(
                        (node.id, dst_id))
        # Check if there is more than one Tx schedule in the same timeslot
        # Also check that a Rx node cannot be a Tx and RXxnode in the same timeslot
        # Also check that a Rx node cannot be listening to more than one Tx node in the same timeslot
        for ts in range(max_columns):
            for ch in range(max_rows):
                if len(tsch_schedules_array[ch, ts]) > 1:
                    print(
                        f'More than one Tx schedule in the same timeslot {ts} and channel {ch}')
                    # print nodes schedule
                    for node in self.nodes.values():
                        node.tsch_print()
                    return False
        # Check if that a node can only be either a Tx or Rx node in the same timeslot
        # For example an invalid schedule is node 3 tx to node 4 at channel 0, and
        # node 4 tx to node 5 at channel 1. This is invalid because node 4 is a Tx
        # node in channel 0 and a Rx node in channel 1
        for ts in range(max_columns):
            tx_nodes = []
            rx_nodes = []
            for ch in range(max_rows):
                if len(tsch_schedules_array[ch, ts]) > 0:
                    tx_nodes.append(tsch_schedules_array[ch, ts][0][0])
                    rx_nodes.append(tsch_schedules_array[ch, ts][0][1])
            if len(tx_nodes) > 0 and len(rx_nodes) > 0:
                if len(set(tx_nodes) & set(rx_nodes)) > 0:
                    print(
                        f'A node cannot be a Tx and Rx node in the same timeslot {ts}')
                    for node in self.nodes.values():
                        node.tsch_print()
                    return False
        # Check if a Rx node can only listen to one Tx node in the same timeslot
        # For example an invalid schedule is node 3 tx to node 4 at channel 0, and
        # node 4 is listening to node 5 at channel 1. This is invalid because node 4
        # is listening to two Tx nodes in the same timeslot
        for ts in range(max_columns):
            rx_nodes = []
            for ch in range(max_rows):
                if len(tsch_schedules_array[ch, ts]) > 0:
                    rx_nodes.append(tsch_schedules_array[ch, ts][0][1])
            if len(rx_nodes) > 0:
                # Check if a node repeats in the list
                if len(rx_nodes) != len(set(rx_nodes)):
                    print(f"rx_nodes: {rx_nodes}")
                    print(f"Set rx_nodes: {set(rx_nodes)}")
                    print(
                        f'A Rx node cannot listen to more than one Tx node in the same timeslot {ts}')
                    for node in self.nodes.values():
                        node.tsch_print()
                    return False
        return True

    def tsch_network_schedules(self) -> np.ndarray:
        # Get the last active timeslot and channel
        max_columns = self.tsch_max_sf
        max_rows = self.tsch_max_ch
        # Create an empty array
        tsch_schedules_array = np.empty((max_rows, max_columns), dtype=object)
        for i in range(max_rows):
            for j in range(max_columns):
                tsch_schedules_array[i, j] = []
        for node in self.nodes.values():
            for sch in node.tsch_get().values():
                if sch.schedule_type == 1:  # Tx?
                    dst_id = sch.dst_id
                    tsch_schedules_array[sch.ch, sch.ts].append(
                        (node.id, dst_id))
        return tsch_schedules_array

    def tsch_nodes_schedules(self):
        routes = {}
        for node_id, schedules in self.nodes.items():
            routes[node_id] = schedules.tsch_get()
        return routes

    def tsch_sendall(self):
        logger.debug(f"Sending all schedules (SF: {self.tsch_slotframe_size})")
        sent = 0
        num_pkts = 0
        payload = None
        for node_id, schedules in self.tsch_nodes_schedules().items():
            for schedule in schedules.values():
                ch = schedule.ch
                ts = schedule.ts
                dst = schedule.dst_id
                schedule_type = schedule.schedule_type
                cell_pkt = Cell_Packet_Payload(payload=payload, type=schedule_type,
                                               channel=ch, timeslot=ts, scr=node_id,
                                               dst=dst)
                cell_packed = cell_pkt.pack()
                if len(cell_packed) > 80:
                    num_pkts += 1
                    logger.debug(
                        f'Sending TSCH packet {num_pkts} with {len(payload)} bytes')
                    # We send the current payload
                    current_sf_size = self.tsch_slotframe_size if num_pkts == 1 else 0
                    # We send the current payload
                    if self.send_tsch_packet(cell_packed, current_sf_size):
                        sent += 1
                    payload = None
                else:
                    payload = cell_packed
        # Send the remain payload if there is one
        time.sleep(2)
        if payload:
            num_pkts += 1
            logger.debug(
                f'Sending TSCH packet {num_pkts} with {len(payload)} bytes')
            current_sf_size = self.tsch_slotframe_size if num_pkts == 1 else 0
            if self.send_tsch_packet(payload, current_sf_size):
                sent += 1
        # Update stats
        self.stats_tsch_pkt_sent += num_pkts
        time.sleep(2)
        return sent == num_pkts

    def send_tsch_packet(self, payload, sf):
        packed_data, serial_pkt = common.tsch_build_pkt(
            payload, sf, self.cycle_sequence_increase())
        # Send NC packet
        return self.reliable_send(packed_data, serial_pkt.reserved0+1)

    # --------------------------------------------------------------------

    def links(self) -> nx.DiGraph:
        """
        Construct a directed graph of neighbor relationships based on RSSI values.
        """
        num_nodes = self.max_node_id + 1
        neighbor_matrix = np.zeros(shape=(num_nodes, num_nodes))
        for node in self.nodes.values():
            neighbors = node.neighbors_get().values()
            for nbr in neighbors:
                src = node.id
                dst = nbr.neighbor_id
                rssi = nbr.rssi
                neighbor_matrix[int(src)][int(dst)] = rssi
        matrix = neighbor_matrix * -1
        graph = nx.from_numpy_array(matrix)
        graph.remove_nodes_from(list(nx.isolates(graph)))
        return graph

    def wait(self) -> bool:
        """Wait for the current cycle to finish."""
        if self.processing_window is not None:
            logger.info("Starting new cycle")
            result = -1

            with Progress(transient=True) as progress:
                task = progress.add_task(
                    "[red]Waiting for the current cycle to finish...", total=self.processing_window)

                while not progress.finished:
                    progress.update(
                        task, completed=self.packet_dissector.sequence)
                    if self.packet_dissector.sequence >= self.processing_window:
                        result = 1
                        progress.update(task, completed=100)
                    time.sleep(0.1)

            logger.info(f"Cycle finished, result: {result}")
            return result
        else:
            return True

    # ---------------------Socket send related functions-------------------

    @property
    def timeout(self):
        return self.__timeout

    @timeout.setter
    def timeout(self, val):
        self.__timeout = val

    def send(self, data):
        if self.socket is not None:
            if self.network_running:
                # Send data to the serial send interface
                self.socket.send(data)
            else:
                logger.warning("Couldn't send data, network is not running")

    def reliable_send(self, data, ack) -> bool:
        """
        Send data reliably to the serial interface.
        Retry sending up to `rtx_limit` times if no ACK is received.
        Return `True` if the ACK is received, `False` otherwise.
        """
        if not self.packet_dissector:
            # Packet dissector not available
            return False

        # Reliable socket data transmission
        rtx_limit = 7
        ack_received = False

        # Send packet and wait for ACK
        for rtx in range(rtx_limit):
            self.send(data)
            time.sleep(self.timeout)
            if self.packet_dissector.ack_pkt is not None:
                if self.packet_dissector.ack_pkt.reserved0 == ack:
                    logger.debug("Correct ACK received")
                    ack_received = True
                    break
                else:
                    logger.debug("Incorrect ACK received")
        else:
            # We reached the maximum number of retries without receiving an ACK
            logger.warning("Failed to send data reliably")

        return ack_received

    # --------------------------socket primitives-----------------------

    def read_socket(self):
        if self.socket is not None:
            while (1):
                try:
                    msg = self.socket.recv(0.1)
                    if (len(msg) > 0):
                        self.packet_dissector.handle_serial_packet(msg)
                except TypeError:
                    pass
                if not self.network_running:
                    break
            logger.debug("Socket reading thread exited.")

    def start_socket(self) -> bool:
        if self.socket is not None:
            # Connect serial
            if self.socket.connect() != 0:
                logger.warning(
                    f'unsuccessful serial connection (host:{self.socket.host}, port: {self.socket.port})')
                return False
            logger.info("Socket up and running")
            # Read serial
            self.read_socket_thread = threading.Thread(
                target=self.read_socket)
            self.read_socket_thread.start()
            return True

    def stop_socket(self):
        if self.socket is not None:
            logger.debug(
                f"Shutting down socket {self.network_running}")
            if self.read_socket_thread is not None:
                self.read_socket_thread.join()
            self.socket.shutdown()

    # --------------------------------Callbacks-----------------------------
    def register_energy_callback(self, callback):
        # Register callback to every node in the network
        for node in self.nodes.values():
            node.energy_register_callback(callback)
        self.energy_callback = callback

    def register_delay_callback(self, callback):
        # Register callback to every node in the network
        for node in self.nodes.values():
            node.delay_register_callback(callback)
        self.delay_callback = callback

    def register_pdr_callback(self, callback):
        # Register callback to every node in the network
        for node in self.nodes.values():
            node.pdr_register_callback(callback)
        self.pdr_callback = callback
    # --------------------------Controller primitives-----------------------

    def stop(self):
        # Clear the running flag
        self.network_running = False
        self.nodes_clear()
        # Clear the packet dissector
        self.packet_dissector.clear()
        # Stop the socket
        self.stop_socket()

    def start(self):
        # Start the socket interface
        sock = self.start_socket()
        if not sock:
            self.stop()
            return
        self.network_running = True

#!/usr/bin/python3
#
# Copyright (C) 2022  Fernando Jurado-Lasso <ffjla@dtu.dk>
# SPDX-License-Identifier: BSD-3-Clause
from sdwsn_controller.routing.router import Router
import networkx as nx
import logging

logger = logging.getLogger(f'main.{__name__}')


class ShortestPath(Router):
    def __init__(
            self,
            network
    ):
        self.__name = "ShortestPath"
        super().__init__(
            network=network
        )

    @property
    def name(self):
        return self.__name

    def run(self, G):
        # Clear all previous routes
        self.network.routes_clear()
        # We want to compute the SP from all nodes to the controller
        path = {}
        sp_dict = nx.single_source_dijkstra_path(G, 1, weight='weight')
        # Create a new graph with the shortest paths
        G_sp = nx.Graph()
        for source, path_g_sp in sp_dict.items():
            # Add nodes from the path
            G_sp.add_nodes_from(path_g_sp)

            # Add edges between consecutive nodes in the path
            G_sp.add_edges_from(zip(path_g_sp[:-1], path_g_sp[1:]))
        # print(f"ShortestPath graph: {G_sp.edges}")
        self.network.routing_graph = G_sp
        for node in list(G.nodes):
            if node > 1:
                node = self.network.nodes_get(node)
                logger.debug("sp from node "+str(node.id))
                try:
                    node_path = nx.dijkstra_path(
                        G_sp, node.id, 1, weight='weight')
                    logger.debug("ShortestPath path")
                    logger.debug(node_path)
                    path[node.id] = node_path
                    # TODO: find a way to avoid forcing the last addr of
                    # sensor nodes to 0.
                    node.route_add(dst_id=0, nexthop_id=node_path[1])
                except nx.NetworkXNoPath:
                    logger.exception("path not found")

        logger.debug("total path")
        logger.debug(path)
        self.network.routes_print()
        return path

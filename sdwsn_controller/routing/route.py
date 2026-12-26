#!/usr/bin/python3
#
# Copyright (C) 2022  Fernando Jurado-Lasso <ffjla@dtu.dk>
# SPDX-License-Identifier: BSD-3-Clause

# This file contains the up-to-date information of the routes currently
# deployed at the WSN.

from sdwsn_controller.common import common
from rich.table import Table
import logging

logger = logging.getLogger(f'main.{__name__}')


# ---------------------------------------------------------------------------
class Route():
    def __init__(
        self,
        dst_id,
        nexthop_id
    ) -> None:
        # assert isinstance(dst_id, str)
        # assert isinstance(nexthop_id, str)
        self.dst_id = dst_id
        self.nexthop_id = nexthop_id

    def is_direct(self) -> bool:
        return self.dst_id == self.nexthop_id

# ---------------------------------------------------------------------------


class RoutingTable():
    def __init__(
        self,
        node
    ) -> None:
        self.node = node
        self.clear()

    def clear(self):
        self.routes = {}
        self.default_route = None

    def size(self):
        return len(self.routes)

    def get_route(self, destination_id: int) -> Route:
        return self.routes.get(destination_id)

    def add_route(self, destination_id: int, nexthop_id: int) -> Route:
        if self.routes.get(destination_id):
            return
        logger.debug(
            f'Node {self.node.id}: add route to {destination_id} via {nexthop_id}')
        route = Route(dst_id=destination_id, nexthop_id=nexthop_id)
        self.routes[destination_id] = route
        return route

    def remove_route(self, destination_id: int):
        logger.debug(f"Node {self.node.id}: remove route to {destination_id}")
        if destination_id in self.routes:
            del self.routes[destination_id]

    def add_default_route(self):
        pass

    def remove_default_route(self):
        pass

    def get_nexthop(self, destination_id: int):
        if destination_id == self.node.id:
            return destination_id
        route = self.get_route(destination_id)
        if route is None:
            logger.debug(
                f"Node {self.node.id}: no nexthop for {destination_id}")
        return route.nexthop_id if route is not None else None

    def print(self):
        table = Table(title="Routing table")

        table.add_column("Source", justify="center",
                         style="cyan", no_wrap=True)
        table.add_column("Destination", justify="center", style="magenta")
        table.add_column("Via", justify="left", style="green")
        for key in self.routes:
            route = self.routes.get(key)
            table.add_row(str(self.node.id), str(
                route.dst_id), str(route.nexthop_id))

        logger.info(f"Routing table\n{common.log_table(table)}")

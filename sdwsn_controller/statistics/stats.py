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

logger = logging.getLogger(__name__)


class Stats():
    def __init__(
        self
    ) -> None:
        self.clear()

    @property
    def num_rcv_packets(self):
        return self.__num_rcv_packets

    def inc_num_rcv_packets(self):
        self.__num_rcv_packets += 1

    @property
    def num_na_packets(self):
        return self.__num_na_packets

    def inc_num_na_packets(self):
        self.__num_na_packets += 1

    @property
    def num_data_packets(self):
        return self.__num_data_packets

    def inc_num_data_packets(self):
        self.__num_data_packets += 1

    @property
    def num_forwarded_packets(self):
        return self.__num_forwarded_packets

    def inc_num_forwarded_packets(self):
        self.__num_forwarded_packets += 1

    # ----------------------- bytes -----------------------
    @property
    def num_na_bytes(self):
        return self.__num_na_bytes

    def inc_num_na_bytes(self, num_bytes):
        self.__num_na_bytes += num_bytes

    @property
    def num_data_bytes(self):
        return self.__num_data_bytes

    def inc_num_data_bytes(self, num_bytes):
        self.__num_data_bytes += num_bytes

    @property
    def num_forwarded_bytes(self):
        return self.__num_forwarded_bytes

    def inc_num_forwarded_bytes(self, num_bytes):
        self.__num_forwarded_bytes += num_bytes

    @property
    def num_rcv_bytes(self):
        return self.__num_rcv_bytes

    def inc_num_rcv_bytes(self, num_bytes):
        self.__num_rcv_bytes += num_bytes

    # ----------------------- clear -----------------------

    def clear(self):
        self.__num_rcv_packets = 0
        self.__num_na_packets = 0
        self.__num_data_packets = 0
        self.__num_forwarded_packets = 0
        self.__num_na_bytes = 0
        self.__num_data_bytes = 0
        self.__num_forwarded_bytes = 0
        self.__num_rcv_bytes = 0

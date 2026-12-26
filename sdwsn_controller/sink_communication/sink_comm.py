#!/usr/bin/python3
#
# Copyright (C) 2022  Fernando Jurado-Lasso <ffjla@dtu.dk>
# SPDX-License-Identifier: BSD-3-Clause

from sdwsn_controller.sink_communication.sink_abc import SinkABC

import logging
import socket

logger = logging.getLogger(f'main.{__name__}')


class SinkComm(SinkABC):
    def __init__(
        self,
        config
    ):
        assert isinstance(config.sink_comm.host_dev, str)
        assert isinstance(config.sink_comm.port_baud, int)
        self.host = config.sink_comm.host_dev
        self.port = config.sink_comm.port_baud
        self.__name = "Socket"
        self.ser = None
        super().__init__()

    @property
    def name(self):
        return self.__name

    @property
    def ser(self):
        return self.__ser

    @ser.setter
    def ser(self, ser):
        self.__ser = ser

    def connect(self):
        self.ser = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_address = (self.host, self.port)
        self.result = self.ser.connect_ex(server_address)
        return self.result

    def read_byte(self):
        return self.ser.recv(1)

    def error_exception(self):
        return socket.error

    def send_stream_bytes(self, stream_bytes):
        self.ser.send(stream_bytes)

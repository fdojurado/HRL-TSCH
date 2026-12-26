#!/usr/bin/python3
#
# Copyright (C) 2022  Fernando Jurado-Lasso <ffjla@dtu.dk>
# SPDX-License-Identifier: BSD-3-Clause

from sdwsn_controller.sink_communication.sink_abc import SinkABC

import logging
import serial

logger = logging.getLogger(f'main.{__name__}')


class SinkSerial(SinkABC):
    def __init__(
        self,
        config
    ):
        assert isinstance(config.sink_comm.host_dev, str)
        assert isinstance(config.sink_comm.port_baud, int)
        self.dev = config.sink_comm.host_dev
        self.baud = config.sink_comm.port_baud
        self.__name = "Serial"
        self.__ser = None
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

    def connect(self, **kwargs):
        self.ser = serial.Serial(self.dev, self.baud)  # open serial port
        return 0

    def read_byte(self):
        return self.ser.read()

    def error_exception(self):
        return serial.SerialException

    def send_stream_bytes(self, stream_bytes):
        self.ser.write(stream_bytes)

#!/usr/bin/python3
#
# Copyright (C) 2022  Fernando Jurado-Lasso <ffjla@dtu.dk>
# SPDX-License-Identifier: BSD-3-Clause
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(f'main.{__name__}')


class TSCHScheduler(ABC):
    def __init__(
            self,
            network
    ) -> None:
        self.__network = network
        super().__init__()

    @property
    def network(self):
        return self.__network

    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def run(self):
        pass

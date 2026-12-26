"""Print packet loss, latency and power for the logs of automated_results.py.

Usage: python summarise.py results/*.csv

Samples start 30 s after the last TSCH schedule reaches the network, so the
start-up phase is left out. All values are averaged per node first and then over
the nodes, as in the paper.
"""
import re
import sys
from collections import defaultdict
from statistics import mean

SENT = re.compile(r"Sending Data pkt \(SEQ: (\d+)\)")
RECEIVED = re.compile(r"Received Data pkt from: \d+\.(\d+), SEQ: (\d+)")
POWER = re.compile(r"Power \(uW\)\s*:\s*(\d+)")


def summarise(path):
    lines = []
    with open(path, errors="replace") as f:
        for line in f:
            # time in microseconds, node id, message
            parts = line.split(" ", 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                lines.append((int(parts[0]), int(parts[1]), parts[2]))
    schedules = [t for t, _, msg in lines if "INFO: SA" in msg]
    if not schedules:
        sys.exit(f"{path}: no TSCH schedule was received, nothing to measure")
    start, end = schedules[-1] + 30e6, lines[-1][0]
    sent, received, power = {}, {}, defaultdict(list)
    for t, node, msg in lines:
        if t < start:
            continue
        if (m := SENT.search(msg)) and t < end - 10e6:
            sent[node, int(m[1])] = t
        elif m := RECEIVED.search(msg):
            received.setdefault((int(m[1]), int(m[2])), t)
        elif m := POWER.search(msg):
            power[node].append(int(m[1]) / 1000)
    loss, latency = [], []
    for node in sorted({n for n, _ in sent}):
        packets = [p for p in sent if p[0] == node]
        arrived = [p for p in packets if p in received]
        loss.append(1 - len(arrived) / len(packets))
        if arrived:
            latency.append(mean(received[p] - sent[p] for p in arrived) / 1000)
    print(path)
    print(f"  packet loss  {100 * mean(loss):.1f} %")
    print(f"  latency      {mean(latency):.0f} ms")
    print(f"  power        {mean(mean(p) for p in power.values()):.2f} mW")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for name in sys.argv[1:]:
        summarise(name)

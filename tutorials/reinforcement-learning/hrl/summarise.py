"""Print packet loss, latency and power for the logs of automated_results.py.

Usage: python summarise.py results/*.csv

Samples start 30 s after the last TSCH schedule reaches the network, so the
start-up phase is left out.
"""
import re
import sys
from collections import defaultdict
from statistics import mean, median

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
    loss = []
    for node in sorted({n for n, _ in sent}):
        packets = [p for p in sent if p[0] == node]
        loss.append(1 - sum(p in received for p in packets) / len(packets))
    latency = [(received[p] - sent[p]) / 1000 for p in sent if p in received]
    print(path)
    print(f"  packet loss  {100 * mean(loss):.1f} %")
    print(f"  latency      {mean(latency):.0f} ms (median {median(latency):.0f} ms)")
    print(f"  power        {mean(mean(p) for p in power.values()):.2f} mW")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for name in sys.argv[1:]:
        summarise(name)

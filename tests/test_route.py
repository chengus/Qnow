"""Replay real or synthetic router IDs against a reference learned cache, without Metal."""
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import unittest


def batches():
    yield [5, 5, 2, 1]
    yield [1, 2, 5]
    yield list(range(32))
    yield list(range(32, 64))
    trace = Path("routing.jsonl")
    if trace.exists():
        with trace.open() as f:
            for line in f:
                d = json.loads(line)
                if d["event"] == "layer" and d["phase"] == "Decode":
                    ids = [e for row in d["expert_ids_by_input"] for e in row]
                    if len(ids) <= 32:
                        yield ids
    rng = random.Random(42)
    for _ in range(500):
        yield rng.choices(range(256), k=rng.choice([8, 32]))


def reference(rows):
    slots, scores, last = {}, {}, {}
    hits = misses = clock = 0
    since = 8
    context = None
    for step, row in enumerate(rows):
        unique = dict.fromkeys(row)
        found = [e for e in unique if e in slots]
        missing = [e for e in unique if e not in slots]
        hits += len(found)
        misses += len(missing)
        if len(slots) + len(missing) > 32:
            since += 1
            if since >= 8:
                context = [((e + step) % 256) / 256 for e in range(256)]
                since = 0

        def decayed(e):
            return scores[e] * math.exp2(-0.01 * (clock - last[e]))

        def keep(e):
            c = decayed(e)
            return (0.4 * (c / (1 + c)) + 0.6 * context[e], e)

        for e in found + missing:
            if e not in slots:
                if len(slots) == 32:
                    victim = min(slots.keys() - unique.keys(), key=keep)
                    slots[e] = slots.pop(victim)
                else:
                    slots[e] = len(slots)
                scores[e], last[e] = 0, clock
            clock += 1
            scores[e], last[e] = decayed(e) + 1, clock
        yield [slots[e] for e in row] + [hits, misses]


class TestRoute(unittest.TestCase):
    def test_replay(self):
        rows = list(batches())
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "route_test"
            subprocess.run(["clang++", "-std=c++20", "-O2", "tests/route_test.cpp",
                            "qnow/csrc/qnow_native.cpp", "-o", exe], check=True)
            result = subprocess.run([exe], input="".join(" ".join(map(str, row)) + "\n"
                                    for row in rows), text=True, capture_output=True,
                                    timeout=60, check=True)
        for line, expected in zip(result.stdout.splitlines(), reference(rows), strict=True):
            self.assertEqual(list(map(int, line.split())), expected)


if __name__ == "__main__":
    unittest.main()

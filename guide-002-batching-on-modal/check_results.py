"""Check that no order is missing, then compare the two runs."""

import csv


def load(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


ids = [row["order_id"] for row in load("orders.csv")]
one = load("run-1000-size-1/results.csv")
many = load("run-1000-size-32/results.csv")

for name, rows in [("size 1", one), ("size 32", many)]:
    assert [row["order_id"] for row in rows] == ids, f"{name}: missing or reordered orders"
    print(f"{name}: {len(rows)} orders,", sum(row["status"] == "review" for row in rows), "for review")

print("Different answers:", sum(a["raw"] != b["raw"] for a, b in zip(one, many)))

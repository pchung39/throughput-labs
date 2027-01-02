"""Make orders.csv: 1,000 made-up delivery notes, each with the answer we expect."""

import csv

with open("orders.csv", "x", newline="") as file:  # "x" stops if the file already exists
    writer = csv.writer(file)
    writer.writerow(["order_id", "note", "expected"])
    for i in range(1000):
        order = f"K-{44050 + i}"
        days = (18 + 7 * i) % 31
        kinds = [
            (f"Order {order} was delivered {days} days ago.", f"delivered {days}"),
            (f"Order {order} is delayed. Try again in 2 days.", "delayed"),
            (f"Order {order} shipped 3 days ago. No delivery scan.", "unknown"),
            (f"Tracking for {order} confirms delivery {days} days ago.", f"delivered {days}"),
        ]
        note, expected = kinds[i % 4]
        writer.writerow([order, note, expected])

print("Created orders.csv with 1000 notes.")

# Guide 002 · From One Request to 1,000 with Batching on Modal

[Read the guide](https://readthroughput.com/guides/batching-on-modal) · [Runner](batch_orders.py) · [All experiments and guides](../README.md)

Send 1,000 short delivery notes to one GPU, first one at a time and then 32 at a time, and compare. The model is NVIDIA Nemotron 3.5 Bolt E2B, served by vLLM on a Modal A10.

| Measure | Size 1 | Size 32 |
|---|---:|---:|
| Total time, seconds | 252.2 | 110.7 |
| Engine time, seconds | 156.6 | 14.6 |
| Notes per second | 6.4 | 68.5 |
| Correct out of 1,000 | 1000 | 1000 |
| Rows for review | 0 | 0 |
| Cost | $0.07 | $0.03 |

This is one run of each size on short, made-up notes. Your times will differ.

## Files

| File | What it does |
|---|---|
| [`make_orders.py`](make_orders.py) | Writes the 1,000 notes to `orders.csv` |
| [`batch_orders.py`](batch_orders.py) | Runs the model on Modal and saves every group of 32 notes, so a stopped run can continue |
| [`check_results.py`](check_results.py) | Compares the two 1,000-note runs |

## Run it

**These commands use paid compute.** You need a Modal account with billing set up.

```sh
git clone https://github.com/pchung39/throughput-labs.git
cd throughput-labs/guide-002-batching-on-modal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install modal
modal setup
```

Make the notes, then try four of them. Look for `4/4 correct`.

```sh
python make_orders.py
modal run batch_orders.py --limit 4
```

Run all 1,000 both ways and compare.

```sh
time modal run batch_orders.py --limit 1000 --size 1
time modal run batch_orders.py --limit 1000 --size 32
python check_results.py
```

Results go to a `run-<limit>-size-<size>` folder. To time a fresh run, rename that folder first. Otherwise the script reuses the saved answers.

The model files stay in a Modal volume. Delete it when you are finished:

```sh
modal volume delete throughput-orders-bolt-e2b-weights
```

The guide was written with `modal` 1.7.1.

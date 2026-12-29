# 003 · Think longer or go bigger?

[Throughput article](https://readthroughput.com/journal/thinking-vs-size) · [Runner](throughput_003_v3.py) · [All experiments](../README.md)

How many correct answers arrive before a user gives up? Each cell counts correct final answers that arrived within the per-request deadline. The denominator stays at 100, including wrong, invalid, empty and late responses.

| Deadline | 4B direct | 9B direct | 4B thinking | 9B thinking |
|---|---:|---:|---:|---:|
| 3 s | 55 | 64 | 0 | 0 |
| 10 s | 55 | 64 | 21 | 8 |
| 20 s | 55 | 64 | 56 | 45 |
| 30 s | 55 | 64 | 70 | 64 |
| 60 s | 55 | 64 | 86 | 83 |
| 120 s | 55 | 64 | 97 | 97 |
| All recorded completions | 55 | 64 | 98 | 99 |

## Try your own deadline

From the repository root, pick a time in seconds. The verifier checks all four sizes and both modes without contacting a provider.

```sh
python3 verify.py 003 --deadline 12.5
```

It checks the runner, dataset and schedule hashes, verifies the recorded jobs against the first pass, independently checks strict JSON success and compares task totals and median times with the saved summary. To count a response, its grade must be correct and its full wall time must be at most the deadline. These are retrospective cutoffs. The runner did not cancel late requests.

## What was measured

The [question set](data/questions.json) contains 25 cases each for arithmetic, GPU selection, order lookup and return policy. The last two tasks share [25 support archives](data/documents.json). Each model answered the same questions once per mode with matched seeds. A single run per condition cannot establish how stable the crossover is.

**Only the first pass is included.** The [schedule](data/schedule.json) planned 1,600 requests across two passes. The [800 recorded responses](data/results.jsonl) cover repeat 1, which is the article’s sample. The log includes final answers, timing, token counts and grades. Separate thinking transcripts and database checkpoints are excluded. See the [task summary](data/summary.csv) and [configuration](data/config.json).

The run used Ollama 0.40.25 on a Modal NVIDIA A10 with Q8_0 weights, temperature 1, top-p 0.95, top-k 20, presence penalty 1.5 and a 16,384-token generation limit. Wall time includes local HTTP inside the GPU machine. Downloads, container startup and warmups fall outside the timer. The article's speed comparison does not predict latency on a laptop or over a remote API.

## Collect a fresh first pass

Check the generated dataset, grader and plan offline first.

```sh
cd 003-thinking
python3 throughput_003_v3.py check
```

On a GPU machine with Ollama running, use the following commands. The smoke test uses 9B. The final command limits the experiment to the published first pass.

```sh
for size in 0.8 2 4 9; do
  ollama pull "qwen3.5:${size}b-q8_0"
done
python3 throughput_003_v3.py smoke --out runs/local
python3 throughput_003_v3.py run --out runs/local --stop-after 1
```

The original Modal entry point is also available. **The following commands use paid compute.** Use a separate Modal environment for a fresh experiment because the runner resumes existing named volumes. The time limit is checked between requests and is not a spending cap. The offline verification above needs no account.

```sh
python3 -m pip install modal==1.7.1
modal setup
modal run throughput_003_v3.py::experiment --phase smoke --minutes 30
modal run --detach throughput_003_v3.py::experiment --phase run --minutes 480 --stop-after 1
```

After the job finishes, retrieve the archive with `modal volume get throughput-003-results v3_run.zip`. Check the number of completed rows before comparing. Resume a paused run with the same command. Do not run two writers against the same volume.

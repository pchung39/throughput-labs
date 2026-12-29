# 002 · How small can a language model be before it breaks?

[Throughput article](https://readthroughput.com/journal/small-models) · [Runner](throughput_002.py) · [All experiments](../README.md)

Four Qwen3.5 sizes, the same 100 prompts and one strict JSON grader. The model proposes a ticket action in text. No tool executes.

## Check the results

Run `python3 verify.py 002` from the repository root. It checks the stored script and case hashes, matches every answer to a prompt, regrades all 400 responses and compares the rebuilt CSV tables with the originals.

| Qwen3.5 | Extract | Choose a tool | Decline | Calculate | Correct | Median time |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 22 | 21 | 17 | 7 | 67/100 | 219 ms |
| 2B | 23 | 24 | 17 | 11 | 75/100 | 373 ms |
| 4B | 25 | 24 | 19 | 15 | 83/100 | 791 ms |
| 9B | 24 | 25 | 22 | 17 | 88/100 | 1,386 ms |

Each skill has 25 cases. Times cover the full request including the local HTTP round trip after warmup. The median includes wrong answers.

### Inspect one disagreement

Look up `extract-hard-03` in the [responses](data/results.csv). The prompt asks for the first delivery. B-8830 arrived May 4 and A-2211 arrived May 1. The 9B returned the first order mentioned. The 4B returned the earlier delivery. Both returned valid JSON.

The [answer key](data/cases.csv) includes system prompts, user prompts, difficulty and expected objects. The grader rejects malformed JSON, duplicate keys, extra or missing fields and wrong values. A valid object can still be wrong. Difficulty was assigned by hand.

### Which run is this?

The article uses the run with **explicit presence penalty 0**, temperature 0, seed 42 and thinking off. The earlier run omitted the penalty field and is excluded. Each size saw the same shuffled order after two warmups, with 4,096 context tokens and a 256-token output limit. Ollama 0.40.25 ran Q8_0 weights on a 32 GB M1 Pro. Prefix caching was left on.

- [Configuration and model digests](data/config.json)
- [Raw results](data/results.jsonl) and [summary by skill and difficulty](data/summary.csv)
- [Memory log](data/memory.jsonl) and [CSV](data/memory.csv). The runner captured loaded bytes but recorded zero RSS samples. Blank peak RSS values mean unavailable.

## Collect a fresh run

Start Ollama and leave the machine idle. Preview is offline. The pilot uses 12 separate practice prompts per model.

```sh
cd 002-small-models
python3 throughput_002.py preview --out runs/local
for size in 0.8 2 4 9; do
  ollama pull "qwen3.5:${size}b-q8_0"
done
python3 throughput_002.py pilot --out runs/local
python3 throughput_002.py run --out runs/local
python3 throughput_002.py report --out runs/local
```

Repeat the run command to resume. Choose a new output path for a new independent trial. The report command reads local logs and works without Ollama.

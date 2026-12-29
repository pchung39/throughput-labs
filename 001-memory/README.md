# 001 · What does a smaller memory footprint buy you?

[Throughput evaluation](https://readthroughput.com/evals/lfm3-1-7b-memory) · [Runner](post_001.py) · [All experiments](../README.md)

A model can remember a code and still fail a parser that expects four digits. This study separates memory allocation, prompt reuse and recall.

## Check the results

From the repository root, run `python3 verify.py 001`. It checks the memory grid, rebuilds the sweep and recall tables, regenerates the long chats, checks the prompt hashes and regrades 720 replies.

| Model | Reported size at 32,768 | Last code correct | Only distinct code correct | Exact answer |
|---|---:|---:|---:|---:|
| LFM3 1.7B | 1.20 GiB | 183/240 | 144/240 | 0/240 |
| Qwen3.5 2B | 1.94 GiB | 214/240 | 214/240 | 214/240 |
| Qwen3 1.7B | 4.51 GiB | 116/240 | 116/240 | 116/240 |

**Memory.** [Twelve original observations](data/memory.jsonl) from Ollama’s `/api/ps` give loaded size at four configured contexts. The rows come from the December 22 runs at 20:03 and 22:05 local time. Only memory rows were selected. No original script digest was recorded for this part.

The article also plots an **estimate** for LFM3. Its reported increase from 16K to 32K was just 32 MiB. The theoretical full-attention cache would grow by 192 MiB at 16-bit precision. Adding 12 KiB per configured token to the reported 32K value gives 1.57 GiB. That adjustment assumes Ollama omitted this cache, which the measurements cannot establish. Loaded size also differs from peak system memory.

**Reuse.** The [sweep](data/sweep/sweep.csv) varies the email after a fixed handbook at 16 target lengths. Each block has five changed emails and one short probe. At targets of 1,008, 1,024 and 1,040 tokens, LFM3 reused under 1% of the prompt on 0, 4 and 5 of the five repeated requests respectively. The target approximates the email’s length. This transition depends on the runtime and prompt layout. See [trial rows](data/sweep/sweep_trials.csv), [raw requests and measurements](data/sweep/raw.jsonl) and [settings](data/sweep/settings.json). The raw rows store prompt hashes. The runner generates the prompts.

**Recall.** Each model sees eight chats at each of three target lengths, with ten box codes per chat. The runner asks about each box separately. The first rule accepts a correct final four-digit number even when the answer contains another code. The second only permits one distinct code. The third requires exactly the correct digits after trimming whitespace. Cutoffs fail all three. See the [breakdown by length](data/recall/recall.csv), [paired chats](data/recall/paired.csv), [answers](data/recall/raw.jsonl) and [settings](data/recall/settings.json). Ten questions in the same chat share context.

## Collect a fresh run

Start Ollama with one request slot and no competing workloads. The recorded follow-ups used Ollama 0.40.25, Python 3.13.15, temperature 0, seed 1 and thinking off. The sweep requires cache counters and full recall requests a 40,960-token context. The runner unloads models between stages.

```sh
cd 001-memory
ollama pull lfm3:1.7b-q4_K_M
ollama pull qwen3.5:2b-q4_K_M
ollama pull qwen3:1.7b
python3 post_001.py --test followup --smoke
```

Once the setup check works, run the three studies separately.

```sh
python3 post_001.py --test memory --models qwen3:1.7b lfm3:1.7b-q4_K_M qwen3.5:2b-q4_K_M
python3 post_001.py --test sweep
python3 post_001.py --test balanced
```

New outputs go under `results/`. Use the printed resume command after an interruption. The older default recall test uses a different design. Use `balanced` to reproduce the 720-question comparison.

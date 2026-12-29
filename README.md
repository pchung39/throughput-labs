<p align="center"><img src="assets/throughput.svg" width="74" alt=""></p>

<h1 align="center">Throughput Labs</h1>

<p align="center">Experiments behind <a href="https://readthroughput.com">Throughput</a> · Open-weight models, in practice.</p>

How small can a model be and still do the job? Does thinking help if the user needs an answer in three seconds? Start with the measured answers, inspect the failures, then run the same questions on your hardware.

## Start with the data

Python 3.12 or 3.13 is enough. The verifier uses the standard library and makes no network requests.

```sh
git clone https://github.com/pchung39/throughput-labs.git
cd throughput-labs
python3 verify.py
```

Try a different time budget on the saved A10 run.

```sh
python3 verify.py 003 --deadline 24
```

At 24 seconds, the thinking 4B had returned **65 correct answers** and the direct 9B had returned **64**. At three seconds, the same comparison was **0 to 64**. Each model saw the same 100 prompts.

## Investigations

| | Question | What the run showed |
|---|---|---|
| <img src="assets/003.webp" width="170" alt="A ball and four model sizes"> | **003 · [Think longer or go bigger?](003-thinking/)** <br> [Read the article](https://readthroughput.com/journal/thinking-vs-size) | With 30 seconds per request, the thinking 4B delivered 70 correct answers. The direct 9B delivered 64. |
| <img src="assets/002.webp" width="170" alt="Four spheres cut by skill"> | **002 · [How small can a language model be before it breaks?](002-small-models/)** <br> [Read the article](https://readthroughput.com/journal/small-models) | The 4B scored 83/100 overall and got all 25 extraction cases right. The 9B scored 88/100 and missed one extraction. |
| <img src="assets/001.webp" width="170" alt="Lines crossing the memory layers"> | **001 · [What does a smaller memory footprint buy you?](001-memory/)** <br> [Read the evaluation](https://readthroughput.com/evals/lfm3-1-7b-memory) | LFM3 finished with the right code 183 times out of 240. It returned just the correct code zero times. |

Each folder contains its original Python runner, recorded outputs and a guide to the scoring rules. Start with [a single row per prompt](002-small-models/data/cases.csv) or [the actual model responses](002-small-models/data/results.csv). The [verification code](verify.py) shows how the comparisons are made.

## What reproducing a result means here

- **Check a published result.** Run `python3 verify.py 002` to regrade 400 saved answers and rebuild the CSVs in a temporary folder. Use `001` or `003` to check the other experiments. A mismatch exits with a nonzero status.
- **Collect new measurements.** Follow the instructions in each folder. This requires Ollama and the indicated model weights. The commands keep new outputs separate from the evidence in Git.
- **Interpret a difference.** Check model digests, prompt format, sampling, warmups, cache behavior and hardware. A seed alone does not guarantee identical answers. Compare models within a study. The Mac and GPU experiments use different tasks and settings.

These are synthetic workloads. The scores describe these cases and runs. If you find a discrepancy, [open an issue](https://github.com/pchung39/throughput-labs/issues) with the experiment number, case ID, command and environment. Please leave private prompts and keys out of reports.

Built by [Paul Chung](https://readthroughput.com/about) · [Observatory](https://github.com/pchung39/observatory) tests model changes against an application.

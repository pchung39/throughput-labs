<p align="center">
  <img src="assets/banner.webp" width="100%" alt="Throughput Labs. Every test here, with receipts.">
</p>

<p align="center">
  The experiments behind <a href="https://readthroughput.com">Throughput</a>: open-weight models, in practice.<br>
  <a href="#start-with-the-data">Check the data</a> · <a href="#investigations">Investigations</a> · <a href="#guides">Guides</a> · <a href="#what-reproducing-a-result-means-here">Reproduce a result</a>
</p>

How small can a model be and still do the job? Does thinking help if the user needs an answer in three seconds? Start with the measured answers, inspect the failures, then run the same questions on your hardware.

## Start with the data

The repo holds 1,920 graded answers from three experiments. One command checks them all in about a second. You need Python 3.12 or 3.13. The verifier uses the standard library and makes no network requests.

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

## Guides

| | Guide | What the run showed |
|---|---|---|
| <img src="assets/guide-002.webp" width="170" alt="Strands gathered through one ring"> | **Guide 002 · [From One Request to 1,000 with Batching on Modal](guide-002-batching-on-modal/)** <br> [Read the guide](https://readthroughput.com/guides/batching-on-modal) | On the same GPU, 32 notes at a time ran at 68.5 notes per second. One at a time ran at 6.4. Both got all 1,000 right. |

## What reproducing a result means here

- **Check a published result.** Run `python3 verify.py 002` to regrade 400 saved answers and rebuild the CSVs in a temporary folder. Use `001` or `003` to check the other experiments. A mismatch exits with a nonzero status.
- **Collect new measurements.** Follow the steps for [001](001-memory/#collect-a-fresh-run), [002](002-small-models/#collect-a-fresh-run) or [003](003-thinking/#collect-a-fresh-first-pass). This requires Ollama and the indicated model weights. The commands keep new outputs separate from the evidence in Git.
- **Interpret a difference.** Check model digests, prompt format, sampling, warmups, cache behavior and hardware. A seed alone does not guarantee identical answers. Compare models within a study. The Mac and GPU experiments use different tasks and settings.

These are synthetic workloads. The scores describe these cases and runs. If you find a discrepancy, [open an issue](https://github.com/pchung39/throughput-labs/issues) with the experiment number, case ID, command and environment. Please leave private prompts and keys out of reports.

---

<img src="assets/throughput.svg" width="20" align="top" alt=""> Built by [Paul Chung](https://readthroughput.com/about) · [Observatory](https://github.com/pchung39/observatory) tests model changes against an application.

<sub>About the banner: each dash is one of the 1,920 graded answers. A thick dash is a correct answer. For 001, that means the last code in the reply was right.</sub>

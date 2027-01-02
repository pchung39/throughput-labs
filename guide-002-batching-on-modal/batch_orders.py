"""Read delivery notes with a model on Modal. Stop any time, then rerun to resume."""

import csv
import json
import time
from pathlib import Path

import modal

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
GROUP = 32  # notes sent to Modal, and saved, at a time

PROMPT = """Read one delivery note. Return exactly one line in one of these forms:
delivered N (the note says it was delivered, N days ago, digits only)
delayed (the note says it is delayed)
unknown (the note does not say it was delivered or delayed)
No punctuation or explanation.

Examples:
Package A-1 arrived 6 days ago. -> delivered 6
Package A-2 left the warehouse 5 days ago. -> unknown
Package A-3 is running late. -> delayed

Note: """

# 1. THE MACHINE: what to install, and where to keep the model between runs.
app = modal.App("throughput-batch-orders")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .pip_install("vllm==0.36.0", "transformers==5.27.1")
    .env({"HF_HUB_CACHE": "/weights"})
)
weights = modal.Volume.from_name("throughput-orders-bolt-e2b-weights", create_if_missing=True)


# 2. THE GPU: load the model once, then answer every group it is sent.
@app.cls(image=image, gpu="A10", max_containers=1, timeout=900, volumes={"/weights": weights})
class Reader:
    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=MODEL,
            revision=REVISION,
            dtype="bfloat16",
            language_model_only=True,  # text only, no images or audio
            max_model_len=512,
            max_num_seqs=GROUP,
            enforce_eager=True,  # start faster
            enable_prefix_caching=False,  # don't reuse the shared instructions between notes
        )
        self.params = SamplingParams(temperature=0, max_tokens=32)
        self.ask(["Reply OK."])  # warm up before anything is timed

    def ask(self, prompts):
        chats = [[{"role": "user", "content": prompt}] for prompt in prompts]
        outputs = self.llm.chat(
            chats,
            self.params,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        return [output.outputs[0].text.strip() for output in outputs]

    @modal.method()
    def read(self, notes, size):
        prompts = [PROMPT + note for note in notes]
        answers = []
        start = time.perf_counter()
        for i in range(0, len(prompts), size):
            answers += self.ask(prompts[i : i + size])
        return answers, time.perf_counter() - start


# 3. THE CHECKPOINT: use a saved group if there is one. Otherwise run it and save it.
def read_or_resume(reader, notes, size, path):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["notes"] != notes:
            raise SystemExit(f"{path} was made from different notes. Move its folder and rerun.")
        return saved, "reused"

    answers, seconds = reader.read.remote(notes, size)
    saved = {"notes": notes, "answers": answers, "seconds": seconds}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(saved, indent=1))
    temp.replace(path)  # the real name appears only once the file is complete
    return saved, "saved"


# 4. THE REPORT: trust an answer only if it matches. Everything else goes to a person.
def write_results(path, orders, answers):
    correct = 0
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["order_id", "status", "days", "follow_up", "raw", "expected"])
        for order, raw in zip(orders, answers, strict=True):
            status, days = "review", ""
            if raw == order["expected"]:
                correct += 1
                status, _, days = raw.partition(" ")
            follow_up = "no" if status == "delivered" else "yes"
            writer.writerow([order["order_id"], status, days, follow_up, raw, order["expected"]])
    return correct


# 5. THE RUN: everything here happens on your laptop.
@app.local_entrypoint()
def main(limit: int = 4, size: int = GROUP):
    if limit < 1 or not 1 <= size <= GROUP:
        raise SystemExit(f"Use --limit 1 or more and --size 1 to {GROUP}.")

    with open("orders.csv", newline="") as file:
        orders = list(csv.DictReader(file))[:limit]
    folder = Path(f"run-{len(orders)}-size-{size}")
    folder.mkdir(exist_ok=True)

    reader = Reader()
    answers, seconds = [], 0
    for start in range(0, len(orders), GROUP):
        path = folder / f"{start:04}.json"
        notes = [order["note"] for order in orders[start : start + GROUP]]
        saved, action = read_or_resume(reader, notes, size, path)
        answers += saved["answers"]
        seconds += saved["seconds"]
        print(f"{action} {path} ({len(answers)}/{len(orders)})")

    correct = write_results(folder / "results.csv", orders, answers)
    print(f"{correct}/{len(orders)} correct | {seconds:.1f} engine s | {len(orders) / seconds:.1f} notes/s")

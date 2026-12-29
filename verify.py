"""Rebuild the published comparisons from saved outputs. No inference or network."""
import argparse
import csv
import hashlib
import json
import math
import runpy
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MEM = ROOT / "001-memory"
SIZE = ROOT / "002-small-models"
THINK = ROOT / "003-thinking"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def rows(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def table(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_tables(source, rebuilt):
    for path in source.glob("*.csv"):
        require(table(path) == table(rebuilt / path.name), f"Table drift: {path.name}")


def memory():
    print("001  Memory, reuse and recall")
    script = MEM / "post_001.py"
    lab = runpy.run_path(str(script))
    data = MEM / "data"
    models = lab["STUDY_MODELS"]
    measurements = rows(data / "memory.jsonl")
    require(Counter((r["model"], r["context"]) for r in measurements) ==
            Counter((m, n) for m in models for n in (4096, 8192, 16384, 32768)), "Memory grid")
    for study in ("sweep", "recall"):
        directory = data / study
        cfg = read(directory / "settings.json")
        require(sha(script.read_bytes()) == cfg["script"], "001 runner changed")
        require(set(cfg["models"]) == set(models) and not cfg["smoke"], "001 model selection")
        trials = rows(directory / "raw.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            lab["report"](Path(tmp), trials)
            check_tables(directory, Path(tmp))
        if study == "sweep":
            # Replay the calibration with measured counts instead of contacting Ollama.
            for (_, target, block), group in groupby(
                trials, key=lambda r: (r["model"], r["target"], r["block"])
            ):
                original = list(group)
                saved = iter(original)

                def replay(messages, budget):
                    r = next(saved, None)
                    require(r is not None and budget == 16, "Sweep plan")
                    require(sha(json.dumps(messages).encode()) == r["prompt_hash"], "Sweep prompt")
                    return {k: r[k] for k in ("cached", "prompt_tokens")}

                generated = lab["cache_block"](replay, target, block, cfg["repeats"])
                require(len(generated) == len(original), "Sweep block size")
                for old, new in zip(original, generated):
                    require(all(old[k] == v for k, v in new.items()), "Sweep measurements")
            probes = [r for r in trials if r["phase"] in ("repeat", "short")]
            require(Counter((r["model"], r["target"], r["phase"]) for r in probes) ==
                    Counter({(m, n, phase): count for m in models for n in lab["LENGTHS"]
                             for phase, count in [("repeat", 5), ("short", 1)]}), "Sweep coverage")
            for r in probes:
                require(math.isclose(100*r["cached"]/r["prompt_tokens"], r["pct"]), "Cache ratio")
            for n in (1008, 1024, 1040):
                block = [r for r in probes if r["model"] == models[0] and
                         r["phase"] == "repeat" and r["target"] == n]
                print(f"  LFM3 {n:4} target   {sum(r['pct'] < 1 for r in block)}/5 below 1% reuse"
                      f"   {median(r['read_s'] for r in block):.3f} s median prefill")
            continue
        chats = {(t, j): lab["long_chat"](j, t) for t in (4000, 16000, 32000) for j in range(8)}
        require(Counter((r["model"], r["target"], r["chat"], r["box"]) for r in trials) ==
                Counter((m, t, j, box) for m in models for (t, j), (_, codes) in chats.items()
                        for box in codes), "Recall coverage")
        for r in trials:
            chat, codes = chats[r["target"], r["chat"]]
            question = f"What is the code for the {r['box']} box? Reply with only the number."
            prompt = chat + [dict(role="user", content=question)]
            require(sha(json.dumps(prompt).encode()) == r["prompt_hash"], "Recall prompt")
            require(codes[r["box"]] == r["code"], "Recall key")
            grades = lab["score_answer"](r["text"], r["code"], r["reason"] == "length")
            require(all(r[k] == v for k, v in grades.items()), "Recall grade")
        for m, expected in zip(models, (183, 214, 116)):
            group = [r for r in trials if r["model"] == m]
            last, exact = (sum(r[k] for r in group) for k in ("last", "exact"))
            require(last == expected, f"Recall score for {m}")
            size = next(r["bytes"] for r in measurements if r["model"] == m and r["context"] == 32768)
            print(f"  {m:20}  {last}/240 last code   {exact:3}/240 exact   {size/2**30:.2f} GiB reported at 32k")


def sizes():
    print("002  Qwen3.5, direct answers")
    script = SIZE / "throughput_002.py"
    lab = runpy.run_path(str(script))
    data = SIZE / "data"
    cfg = read(data / "config.json")
    require(sha(script.read_bytes()) == cfg["script_sha256"], "002 runner changed")
    cases = lab["cases"]()
    require(sha(json.dumps(cases).encode()) == cfg["cases_sha256"], "002 prompts")
    require(cases == table(data / "cases.csv"), "002 answer key")
    results = rows(data / "results.jsonl")
    key = {q["id"]: q for q in cases}
    require(Counter((r["model"], r["id"]) for r in results) ==
            Counter((m, i) for m in lab["MODELS"] for i in key), "002 coverage")
    for r in results:
        q = key[r["id"]]
        require(all(r[k] == v for k, v in q.items()), f"Changed question {r['id']}")
        require(lab["score"](q, r["answer"]) == r["score"], f"Grade for {r['id']}")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        lab["write_csv"](dest / "cases.csv", cases)
        lab["write_csv"](dest / "results.csv", results)
        lab["write_csv"](dest / "memory.csv", rows(data / "memory.jsonl"))
        summary = []
        for m, expected in zip(lab["MODELS"], (67, 75, 83, 88)):
            group = [r for r in results if r["model"] == m]
            total = lab["stats"](group, m, "all", "all")
            require(total["correct"] == expected, f"Score for {m}")
            print(f"  {m:20}  {expected}/100   {total['p50_ms']:7.1f} ms median")
            for skill in ("all",) + lab["SKILLS"]:
                for level in ("all",) + lab["LEVELS"]:
                    subset = [r for r in group if skill in ("all", r["skill"])
                              and level in ("all", r["difficulty"])]
                    if subset:
                        summary.append(lab["stats"](subset, m, skill, level))
        lab["write_csv"](dest / "summary.csv", summary)
        check_tables(data, dest)


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key")
    return result


def correct_answer(row, expected):
    """Independently check the binary pass condition without importing Modal."""
    try:
        answer = json.loads(row["answer"], object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return False
    if answer != expected:
        return False
    return all(type(answer[k]) in (float, int) if k == "amount"
               else type(answer[k]) is type(v) for k, v in expected.items())


def thinking(deadline):
    print("003  Correct answers by deadline, first pass only")
    data = THINK / "data"
    cfg = read(data / "config.json")
    require(sha((THINK / "throughput_003_v3.py").read_bytes()) == cfg["script_sha256"],
            "003 runner changed")
    questions = read(data / "questions.json")
    documents = read(data / "documents.json")
    schedule = read(data / "schedule.json")
    for name, obj in [("dataset", [questions, documents]), ("schedule", schedule)]:
        require(sha(json.dumps(obj, sort_keys=True).encode()) == cfg[name + "_sha256"], name)
    key = {q["id"]: q["expected"] for q in questions}
    jobs = {j["uid"]: j for j in schedule if j["repeat"] == 1}
    results = rows(data / "results.jsonl")
    require(len(jobs) == 800 and len(key) == 100 and len(schedule) == cfg["planned"], "003 plan")
    require(Counter(r["uid"] for r in results) == Counter(jobs.keys()), "003 first pass coverage")
    groups = defaultdict(list)
    for r in results:
        job = jobs[r["uid"]]
        require(all(r[k] == v for k, v in job.items()), f"Job {r['uid']}")
        require(r["expected"] == key[r["id"]], "003 answer key")
        require(correct_answer(r, key[r["id"]]) == (r["grade"] == "correct"), f"Grade {r['uid']}")
        groups[r["size"], r["mode"]].append(r)
    summary = table(data / "summary.csv")
    require(len(summary) == 32, "003 summary")
    for line in summary:
        part = [r for r in groups[line["size"], line["mode"]] if r["task"] == line["task"]]
        require(len(part) == int(line["n"]) == 25, "003 task size")
        for grade in ("correct", "wrong", "invalid", "no_answer"):
            require(sum(r["grade"] == grade for r in part) == int(line[grade]), "003 task grades")
        require(median(r["wall_s"] for r in part) == float(line["median_s"]), "003 latency")
    print("  Seconds    0.8B off/on    2B off/on    4B off/on    9B off/on")
    for sec in sorted({3, 10, 20, 30, 60, 120, deadline, math.inf}):
        counts = [sum(r["grade"] == "correct" and r["wall_s"] <= sec
                      for r in groups[s, m]) for s in cfg["sizes"] for m in ("off", "on")]
        if sec == 30:
            require(counts[4:] == [55, 70, 64, 64], "30-second comparison")
        if sec == math.inf:
            require(counts == [34, 49, 30, 73, 55, 98, 64, 99], "003 totals")
        label = "all" if sec == math.inf else f"{sec:g}"
        print(f"  {label:>7} " + "     ".join(f"  {a:3}/{b:<3}" for a, b in zip(counts[::2], counts[1::2])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", choices=["001", "002", "003", "all"], default="all")
    parser.add_argument("--deadline", type=float, default=30, help="Include a custom deadline in seconds for 003")
    args = parser.parse_args()
    if args.deadline < 0 or not math.isfinite(args.deadline):
        parser.error("Deadline must be nonnegative and finite")
    if args.study in ("001", "all"):
        memory()
    if args.study in ("002", "all"):
        sizes()
    if args.study in ("003", "all"):
        thinking(args.deadline)
    print("Verified against the saved runs. No model requests made.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        sys.exit(f"Verification failed: {error}")

"""Throughput 001: LFM3 keeps less in memory. What does that buy you, and what does it cost?

Follow-up experiments (Python 3.9+, Ollama running, one user at a time):
    python3 post_001.py --test followup --smoke
    python3 post_001.py --test followup
Or run separately with --test sweep and --test balanced.
Use --audit path/to/raw.jsonl to regrade an original thinking-off recall run.
Smoke results are for setup only. Full balanced runs use 720 individual calls
plus warmups. Blocks resume with the printed command. The studies use fixed
settings, ignore legacy tuning flags, and unload each tested model between stages.

Test 1, memory (the promise): how much memory does each extra token of context need?
Test 2, reuse (one price): when part of a prompt changes, how much must be read again?
Test 3, recall (another price): in a long chat, can it still find what you told it?

Test 2 sends one unchanging handbook with something new on every request, four ways:
  time-first       system: time + handbook     user: question
  own-message      system: handbook            user: a new customer email (long)
  same-message     user: handbook + a new customer email (long)
  same-but-short   user: handbook + time + question (short)

Test 3 hides ten box codes in a long everyday chat, evenly spaced, then asks for each one.

Python 3.9+, no packages. Ollama must be running, version 0.40.12 or newer.
  ollama pull qwen3:1.7b              (same size as LFM3, ordinary design)
  ollama pull lfm3:1.7b-q4_K_M        (the llama.cpp build, so both run on the same engine)
  python post_001.py                 all three tests
  python post_001.py --test recall   only one of them (memory, reuse or recall)
  python post_001.py --test recall --think      let the models think before they answer
  python post_001.py --tables results/<time>    rebuild the tables from a run you stopped early

Results go to results/<time>/: raw.jsonl (every measurement) and table.md.
"""

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from statistics import median

QUESTIONS = ["How many days do I have to return a lamp?", "Who approves a large refund?",
             "Can I ship to Canada?", "What does rule 12 say?", "Is gift wrap free?",
             "How long is the warranty on tools?", "What happens if a parcel is lost?",
             "Can I change my address after ordering?"]
ITEMS = ["lamps", "tools", "rugs", "chairs", "kettles", "tents", "radios", "desks"]
LAYOUTS = ["time-first", "own-message", "same-message", "same-but-short"]
# KiB of cache per token at 16-bit, worked out from each model's published config:
# 2 (key and value) x layers that keep everything x KV heads x head size x 2 bytes / 1024
PREDICTED = {"lfm3": 2 * 6 * 4 * 128 * 2 / 1024, "qwen3:4b": 2 * 36 * 8 * 128 * 2 / 1024}
PREDICTED["qwen3:4b-instruct"] = PREDICTED["qwen3:4b"]  # same layers, trained to answer directly
PREDICTED["qwen3:1.7b"] = 2 * 28 * 8 * 128 * 2 / 1024  # 28 layers, and every one keeps everything
PREDICTED["lfm3:1.7b-q4_K_M"] = PREDICTED["lfm3"]  # same model, packed for the engine Qwen uses
GIB = 1024 ** 3
ROOM = {False: 1500, True: 3000}  # most tokens one recall answer may use, without and with thinking


def handbook(edition, rules):
    lines = [f"Store handbook, edition {edition}. Answer questions in one short sentence."]
    for n in range(1, rules + 1):
        lines.append(f"Rule {n}: customers may return {ITEMS[n % 8]} within {10 + n * 7 % 50} days, "
                     f"and refunds above ${50 + n * 13 % 400} need approval from desk {n % 9 + 1}.")
    return "\n".join(lines)


def email(run, sentences=45):
    """A customer email of roughly 1,000 tokens that differs from its first word."""
    name = ["Ana", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hugo"][run % 8]
    lines = [f"{name} {run} wrote:"]
    for n in range(sentences):
        lines.append(f"On day {run * 3 + n + 1} I checked order {run * 1000 + n * 37 + 101} and the "
                     f"{ITEMS[(n + run) % 8]} were still late by {(n * 5 + run) % 19 + 1} days.")
    return " ".join(lines) + " What should I do next?"


def messages(layout, book, run, sentences):
    now = f"Current time: 2026-12-22 {9 + run // 60:02d}:{run % 60:02d}:07"
    question = QUESTIONS[run % len(QUESTIONS)]
    if layout == "time-first":
        return [{"role": "system", "content": f"{now}\n{book}"}, {"role": "user", "content": question}]
    if layout == "own-message":
        return [{"role": "system", "content": book}, {"role": "user", "content": email(run, sentences)}]
    if layout == "same-message":
        return [{"role": "user", "content": f"{book}\n{email(run, sentences)}"}]
    return [{"role": "user", "content": f"{book}\n{now}\n{question}"}]


def ask(host, model, msgs, words, context=8192):
    """Stream one answer. Return Ollama's own timings plus the wait we measured ourselves."""
    body = {"model": model, "messages": msgs, "stream": True, "keep_alive": "10m",
            "options": {"num_predict": words, "num_ctx": context, "temperature": 0}}
    request = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, text = time.perf_counter(), None, ""
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            for line in response:
                part = json.loads(line)
                if part.get("error"):
                    sys.exit(f"Ollama error for {model}: {part['error']}")
                message = part.get("message") or {}
                piece = message.get("content") or message.get("thinking") or ""
                if piece and first is None:
                    first = time.perf_counter() - start
                text += piece
                if part.get("done"):
                    return {"first_word_s": first, "prompt_tokens": part.get("prompt_eval_count"),
                            "reused_tokens": part.get("prompt_eval_cached_count"),
                            "read_s": part.get("prompt_eval_duration", 0) / 1e9,
                            "load_s": part.get("load_duration", 0) / 1e9,
                            "written_tokens": part.get("eval_count"),
                            "write_s": part.get("eval_duration", 0) / 1e9, "text": text}
    except urllib.error.HTTPError as exc:
        sys.exit(f"Ollama refused {model}: {exc.read().decode(errors='replace')[:300]}\n"
                 f"If the model is missing, run: ollama pull {model}")
    except urllib.error.URLError as exc:
        sys.exit(f"Cannot reach Ollama at {host} ({exc.reason}). Start the Ollama app first.")
    sys.exit(f"Ollama closed the stream early for {model}.")


def post(host, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(host + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def unload(host, model):
    """Ask Ollama to drop the model, then wait until it is gone."""
    post(host, "/api/generate", {"model": model, "keep_alive": 0})
    for _ in range(60):
        if not any(loaded(m, model) for m in post(host, "/api/ps").get("models", [])):
            return
        time.sleep(0.5)
    sys.exit(f"Ollama did not unload {model}. Quit and reopen Ollama, then try again.")


def loaded(entry, model):
    full = model if ":" in model else model + ":latest"
    return entry.get("name") in (model, full) or entry.get("model") in (model, full)


def memory_test(args, save):
    rows = []
    for model in args.models:
        sizes = []
        for context in args.contexts:
            if len(sizes) > 1:  # stop before a load that would not fit
                (c0, s0), (c1, s1) = sizes[-2:]
                guess = s1 + (s1 - s0) / (c1 - c0) * (context - c1)
                if guess > args.max_gb * GIB:
                    print(f"{model:17} skipped {context}: would need about {guess / GIB:.1f} GiB")
                    break
            unload(args.host, model)
            ask(args.host, model, [{"role": "user", "content": "Say hello."}], 2, context)
            entry = next((m for m in post(args.host, "/api/ps")["models"] if loaded(m, model)), None)
            if not entry:
                sys.exit(f"Ollama does not list {model} as loaded.")
            actual = entry.get("context_length") or context
            sizes.append((actual, entry["size"]))
            row = dict(test="memory", model=model, context=actual, bytes=entry["size"], engine=entry.get("runner"),
                       on_gpu=entry.get("size_vram"))
            rows.append(row)
            save(row)
            print(f"{model:17} context {actual:6}   {entry['size'] / GIB:5.2f} GiB")
        unload(args.host, model)
    return rows


def memory_table(rows, args):
    contexts = sorted({r["context"] for r in rows})
    out = ["## Memory: the promise", "",
           "| Model | " + " | ".join(f"{c:,} tokens" for c in contexts) +
           " | Measured per token | Predicted per token |", "|---" * (len(contexts) + 3) + "|"]
    notes = []
    for model in args.models:
        mine = sorted((r["context"], r["bytes"]) for r in rows if r["model"] == model)
        cells = [next((f"{b / GIB:.2f} GiB" for c, b in mine if c == want), "skipped") for want in contexts]
        guess, measured = PREDICTED.get(model), None
        if any(r.get("engine") == "mlx" for r in rows if r["model"] == model):
            # MLX adds memory as a chat grows instead of reserving it, so this test cannot see it.
            notes.append(f"{model} ran on MLX, which does not reserve memory up front. Its sizes here are not "
                         "comparable. Use a llama.cpp build such as lfm3:1.7b-q4_K_M.")
            guess = None
        elif len(mine) > 1 and mine[-1][0] > mine[0][0]:
            measured = (mine[-1][1] - mine[0][1]) / (mine[-1][0] - mine[0][0]) / 1024
        out.append(f"| {model} | " + " | ".join(cells) +
                   f" | {f'{measured:.1f} KiB' if measured is not None else 'n/a'}"
                   f" | {f'{guess:.0f} KiB' if guess else 'not worked out'} |")
        if model.startswith("lfm3") and measured is not None:
            notes.append(f"{model}: do not quote this measurement. LFM3 has two caches, and Ollama 0.40 appears to "
                         "count only the small one. See the KV buffer size lines in ~/.ollama/logs/server.log.")
        if measured and guess and measured / guess > 1.6:
            notes.append(f"{model} used {measured / guess:.1f}x the prediction. Ollama may be reserving room "
                         "for several users at once. Set OLLAMA_NUM_PARALLEL=1, restart Ollama and run again.")
    return "\n".join(out + ([""] + notes if notes else []))


def reuse_test(args, folder, save):
    rows = []
    for model in args.models:
        print(f"\nLoading {model}")
        ask(args.host, model, [{"role": "user", "content": "Say hello."}], 2)
        entry = next((m for m in post(args.host, "/api/ps")["models"] if loaded(m, model)), {})
        engine = entry.get("runner") or "not reported (see the RUNNER column of: ollama ps)"
        print(f"{model:17} engine: {engine}")
        for layout in LAYOUTS:
            # A new edition for each block, so nothing is reused from the block before.
            book = handbook(f"{model}/{layout}/{folder.name}", args.rules)
            for run in range(args.runs + 1):  # run 0 is the first, unreused request
                row = dict(test="reuse", model=model, layout=layout, run=run, engine=engine,
                           **ask(args.host, model, messages(layout, book, run, args.sentences), args.words))
                rows.append(row)
                save(row)
                print(f"{model:17} {layout:14} {'first ' if run == 0 else f'repeat {run}'}  "
                      f"read {row['read_s']:6.2f} s   reused {row['reused_tokens'] or 0} "
                      f"of {row['prompt_tokens']} tokens")
    return rows


# ------------------------------------------------------------------ recall

BOXES = ["red", "blue", "green", "silver", "wooden", "striped", "paper", "copper", "yellow", "glass"]
SMALL_TALK = [
    ("I'm thinking of {verb} the {thing} this weekend, but {worry}.",
     "That sounds manageable. Start small, and give yourself {time} longer than you expect."),
    ("My {person} says {verb} the {thing} is a waste of time because {worry}.",
     "Your {person} may have a point, but it depends on how often you use it."),
    ("Is it normal that {verb} the {thing} took me {time}?",
     "Yes, that is common the first time. It usually gets quicker once you have a routine."),
    ("I read an article about {verb} the {thing}, and it said {worry}.",
     "Articles like that often leave out the details. I would test it yourself for {time} first."),
]
WORDS = {
    "verb": ["painting", "moving", "repairing", "cleaning", "replacing", "sorting", "measuring", "selling"],
    "thing": ["bookshelf", "garden fence", "kitchen table", "old bicycle", "garage door", "camping stove",
              "piano", "back porch", "record player", "sewing machine", "window frame", "coffee grinder"],
    "worry": ["the weather looks bad", "I don't have the right tools", "it might cost too much",
              "the neighbours could complain", "I hurt my shoulder last month", "nobody has time to help",
              "the instructions are missing", "the paint never dries in winter"],
    "person": ["sister", "neighbour", "uncle", "roommate", "manager", "best friend"],
    "time": ["an hour", "two days", "most of a morning", "about a week", "twenty minutes", "a whole evening"],
}


def long_chat(seed, tokens):
    """Everyday chat of roughly this many tokens, with ten codes spread through it."""
    rng = random.Random(seed)
    codes = dict(zip(rng.sample(BOXES, len(BOXES)), rng.sample(range(1000, 10000), len(BOXES))))
    target, chat, used, facts = tokens * 4.4, [], 0, list(codes.items())
    marks = [target * (i + 0.5) / len(facts) for i in range(len(facts))]
    while used < target or facts:
        if facts and (used >= target or used >= marks[len(codes) - len(facts)]):
            box, code = facts.pop(0)
            pair = (f"Before I forget, the code for the {box} box is {code}.", "Noted.")
        else:
            pick = {k: rng.choice(v) for k, v in WORDS.items()}
            pair = tuple(line.format(**pick) for line in rng.choice(SMALL_TALK))
        chat += [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
        used += len(pair[0]) + len(pair[1]) + 24
    return chat, codes


def maker_settings(model, think):
    """What each maker recommends on its Hugging Face page (read December 2026)."""
    if model.startswith("lfm3"):
        return {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1}
    if model.startswith("qwen3:"):
        return {"temperature": 0.6 if think else 0.7, "top_p": 0.95 if think else 0.8, "top_k": 20, "min_p": 0}
    sys.exit(f"I don't have recommended settings for {model}. Leave out --recommended.")


def ask_recall(host, model, msgs, context, think=False, recommended=False):
    """One full answer. Thinking is off unless asked for, so the test measures recall and not reasoning."""
    body = {"model": model, "messages": msgs, "stream": False, "think": think, "keep_alive": "10m",
            "options": {"num_predict": ROOM[think], "num_ctx": context, "seed": 1,
                        **(maker_settings(model, think) if recommended else {"temperature": 0})}}
    request = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        sys.exit(f"Ollama refused {model}: {exc.read().decode(errors='replace')[:300]}")
    except OSError as exc:
        sys.exit(f"Ollama stopped answering during {model}: {exc}. Try smaller --chat-tokens.")


def grade(reply, code):
    """Judge the last four-digit number. Models may talk first, or repeat themselves, without losing the point."""
    text = (reply.get("message") or {}).get("content") or ""
    if reply.get("done_reason") == "length":
        return "cut off", text  # it kept writing and never got to an answer
    return last_number(text, code), text


def last_number(text, code):
    numbers = re.findall(r"\b\d{4}\b", text.split("</think>")[-1])
    return "none" if not numbers else "found" if numbers[-1] == str(code) else "wrong"


def regrade(row):
    """Grade a saved answer again. Answers that ran out of room stay cut off."""
    result = last_number(row["text"], row["code"])
    if row["result"] == "cut off" or (row["result"] == "none" and result != "none"):
        result = "cut off"
    return {**row, "result": result}


def check_no_thinking(args):
    """Stop before the long tests if a model thinks even when told not to."""
    for model in args.models:
        reply = ask_recall(args.host, model, [
            {"role": "user", "content": "The code for the tin box is 4821. The code for the oak box is 7350."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "What is the code for the tin box? Reply with only the number."}], 4096)
        message = reply.get("message") or {}
        text = message.get("content") or ""
        if message.get("thinking") or "think>" in text or reply.get("done_reason") == "length":
            sys.exit(f"{model} keeps thinking even with thinking off, so the recall test would be unfair.\n"
                     f"It wrote: {(message.get('thinking') or text)[:160]!r}\n"
                     "Avoid the plain qwen3:4b tag, which always thinks. Use qwen3:1.7b or qwen3:4b-instruct.")
        print(f"{model:17} answers directly: {text.strip()[:40]!r}")
        unload(args.host, model)


def longest_context(host, model):
    """The most tokens this model accepts, or None if Ollama does not say."""
    info = post(host, "/api/show", {"model": model}).get("model_info") or {}
    return next((v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)), None)


def recall_test(args, save):
    rows = []
    for model in args.models:
        limit = longest_context(args.host, model)
        for tokens in args.chat_tokens:
            context = min(tokens + tokens // 3 + 1024 + ROOM[args.think], limit or 10 ** 9)
            for seed in range(args.chats):
                chat, codes = long_chat(seed, tokens)
                for place, (box, code) in enumerate(codes.items()):
                    question = f"What is the code for the {box} box? Reply with only the number."
                    data = ask_recall(args.host, model, chat + [{"role": "user", "content": question}], context,
                                      args.think, args.recommended)
                    size = data.get("prompt_eval_count") or 0
                    if size + ROOM[args.think] + 50 > context:
                        sys.exit(f"The {tokens}-token chat did not fit for {model}, so the test would be unfair. "
                                 "Use smaller --chat-tokens.")
                    result, text = grade(data, code)
                    row = dict(test="recall", model=model, target=tokens, chat=seed, place=place, box=box,
                               code=code, result=result, prompt_tokens=size, text=text, think=args.think,
                               recommended=args.recommended,
                               thinking=(data.get("message") or {}).get("thinking") or "",
                               written_tokens=data.get("eval_count"))
                    rows.append(row)
                    save(row)
                    print(f"{model:17} {size:6} tokens  code {place + 1:2} of {len(codes)}  {result}"
                          + ("" if result == "found" else f"   wanted {code}, it said: {' '.join(text.split())[-70:]!r}"))
        unload(args.host, model)
    return rows


def recall_table(rows, args):
    out = ["## Recall: another price", "",
           f"{len(BOXES)} hidden codes per chat, {args.chats} chats per length, "
           f"thinking {'on' if args.think else 'off'}, "
           f"{'settings each maker recommends' if args.recommended else 'temperature 0'}.", "",
           "| Model | Chat length | Found | First half of chat | Second half | Wrong number | No number | Cut off |",
           "|---|---|---|---|---|---|---|---|"]
    half = len(BOXES) // 2
    for model in args.models:
        for tokens in args.chat_tokens:
            mine = [r for r in rows if r["model"] == model and r["target"] == tokens]
            if len(mine) < len(BOXES) * args.chats:
                out.append(f"| {model} | {tokens:,} tokens asked for | not finished | | | | | |")
                continue
            hit = lambda group: f"{sum(r['result'] == 'found' for r in group)}/{len(group)}"
            size = round(median(r["prompt_tokens"] for r in mine), -2)
            out.append(f"| {model} | {size:,.0f} tokens | {hit(mine)} | "
                       f"{hit([r for r in mine if r['place'] < half])} | "
                       f"{hit([r for r in mine if r['place'] >= half])} | "
                       f"{sum(r['result'] == 'wrong' for r in mine)} | {sum(r['result'] == 'none' for r in mine)} | "
                       f"{sum(r['result'] == 'cut off' for r in mine)} |")
    missed = [r for r in rows if r["result"] != "found"]
    if missed:
        out += ["", "### What it said when it missed", ""]
        for r in missed:
            said = " ".join(r["text"].replace("`", "'").split())
            said = said if len(said) < 160 else said[:75] + " ... " + said[-75:]
            out.append(f"- {r['model']}, {r['prompt_tokens']:,} tokens, chat {r['chat'] + 1}, code {r['place'] + 1}: "
                       f"wanted {r['code']}, said `{said or '(nothing)'}`")
            notes = " ".join(r.get("thinking", "").replace("`", "'").split())
            if r["result"] == "cut off" and notes:
                out.append(f"  - still thinking when it ran out of room, last words: `... {notes[-200:]}`")
    return "\n".join(out)


def reuse_table(rows, args):
    knows_reuse = any(r["reused_tokens"] is not None for r in rows)
    out = ["## Reuse: the price", "", "Seconds spent reading the prompt. Later requests show the median, then fastest to slowest.", "",
           "| Model | Arrangement | Request 1 | Request 2 | Later requests | "
           "Later: wait for first word | Later: prompt reused |", "|---|---|---|---|---|---|---|"]
    for model in args.models:
        for layout in LAYOUTS:
            mine = [r for r in rows if r["model"] == model and r["layout"] == layout]
            if len(mine) < 3:
                out.append(f"| {model} | {layout} | not finished | | | | |")
                continue
            # Request 2 stays separate: some engines only learn what to save on that one.
            cold, second, warm = mine[0], mine[1], mine[2:]
            read = [r["read_s"] for r in warm]
            reuse = "not reported"
            if knows_reuse:
                reuse = f"{median((r['reused_tokens'] or 0) / max(r['prompt_tokens'] or 1, 1) for r in warm):.0%}"
            wait = [r["first_word_s"] for r in warm if r["first_word_s"] is not None]
            out.append(f"| {model} | {layout} | {cold['read_s']:.2f} s | {second['read_s']:.2f} s | "
                       f"{median(read):.2f} s ({min(read):.2f} to {max(read):.2f}) | "
                       f"{f'{median(wait):.2f} s' if wait else 'n/a'} | {reuse} |")
    return "\n".join(out)


def rebuild(args):
    source = Path(args.tables) / "raw.jsonl"
    if not source.exists():
        sys.exit(f"No raw.jsonl in {args.tables}.")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    for test, table in (("memory", memory_table), ("reuse", reuse_table)):
        mine = [r for r in rows if r["test"] == test]
        if mine:
            args.models = list(dict.fromkeys(r["model"] for r in mine))
            args.runs = max((r.get("run", 1) for r in mine), default=1)
            print(table(mine, args) + "\n")
    mine = [regrade(r) for r in rows if r["test"] == "recall"]
    if mine:
        args.models = list(dict.fromkeys(r["model"] for r in mine))
        args.chat_tokens = sorted({r["target"] for r in mine})
        args.chats = len({r["chat"] for r in mine})
        args.think = bool(mine[0].get("think"))
        args.recommended = bool(mine[0].get("recommended"))
        print(recall_table(mine, args))


# Follow-up studies. These use the original generators above, but keep their own
# settings and output directory so they cannot silently pool incompatible runs.
import csv
import hashlib
import platform
from collections import defaultdict

STUDY_MODELS = ["lfm3:1.7b-q4_K_M", "qwen3.5:2b-q4_K_M", "qwen3:1.7b"]
LENGTHS = [128, 256, 512, 768, 896, 960, 992, 1008, 1024, 1040, 1056, 1088, 1152, 1280, 1536, 2048]


def score_answer(text, code, cutoff=False):
    # Preserve the published rule. Additional metrics are sensitivity checks.
    nums = re.findall(r"\b\d{4}\b", text.split("</think>")[-1])
    return dict(last=int(not cutoff and bool(nums) and nums[-1] == str(code)),
                unique=int(not cutoff and set(nums) == {str(code)}),
                exact=int(not cutoff and text.strip() == str(code)),
                multiple=int(len(set(nums)) > 1), cutoff=int(cutoff))


def save_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def report(folder, rows):
    groups = defaultdict(list)
    lines = ["# Throughput 001 • follow-up", "", "Counts include completed trials only. Check sample sizes before comparing.", ""]
    def table(title, name, data):
        if not data:
            return
        save_csv(folder / name, data)
        lines.extend(["## " + title, "", "| " + " | ".join(data[0]) + " |",
                      "|" + "---|" * len(data[0])])
        lines.extend("| " + " | ".join(map(str, r.values())) + " |" for r in data)
        lines.append("")
    for r in rows:
        if r['test']=='sweep' and r['phase'] in ('repeat','short'):
            groups[r['model'],r['target'],r['phase']].append(r)
    if groups:
        cols=['model','target','phase','index','prior','delta','cached','prompt_tokens','pct','read_s','wall_s']
        save_csv(folder/'sweep_trials.csv',[{c:r[c] for c in cols} for g in groups.values() for r in g])
    summary = []
    for (m,t,phase),g in sorted(groups.items()):
        def med(k):
            return round(median(x[k] for x in g), 4)
        summary.append(dict(model=m, prior_target=t, next_prompt=phase, n=len(g),
            prior_min=min(x['prior'] for x in g), prior_max=max(x['prior'] for x in g),
            next_delta=med('delta'), cached=med('cached'), reuse_pct=med('pct'),
            near_zero=sum(x['pct'] < 1 for x in g), read_s=med('read_s'),
            fastest_s=min(x['read_s'] for x in g), slowest_s=max(x['read_s'] for x in g)))
    if summary:
        lines.extend(["Email lengths are measured changes in full chat token counts relative to the handbook alone, not exact token divergence positions. Repeat changes to a similar length email. Short switches to a fixed short question. Near zero means under 1% of the full request reused. Times are prompt evaluation only. Medians except ranges and counts. Each block has one short probe.", ""])
        table("Cache sweep", "sweep.csv", summary)
    recalls = [r for r in rows if r['test']=='recall']
    def scores(key):
        sets = defaultdict(list)
        for r in recalls:
            sets[r['model'], r['target'], key(r)].append(r)
        return [dict(model=m, target=t, group=k, n=len(g),
                     min_tokens=min(r['prompt_tokens'] for r in g),
                     max_tokens=max(r['prompt_tokens'] for r in g),
                     **{a:sum(r[a] for r in g) for a in ['last','unique','exact','multiple','cutoff']})
                for (m,t,k),g in sorted(sets.items())]
    if recalls:
        cols=['model','target','chat','place','box','code','prompt_tokens','last','unique','exact','multiple','cutoff']
        save_csv(folder/'answers.csv',[{c:r[c] for c in cols} for r in recalls])
        lines.extend(["Last = final four-digit answer correct. Unique = only one distinct four-digit number and correct. Exact = entire trimmed response equals expected code. Cutoffs fail all three. Multiple counts all replies with competing codes. Each chat contains ten dependent questions. Position is ordinal, 1 earliest. Targets are generator settings, use actual token ranges.", ""])
        table("Recall", "recall.csv", scores(lambda r:'all'))
        table("By chat seed", "chats.csv", scores(lambda r:r['chat']))
        table("By position", "positions.csv", scores(lambda r:r['place']+1))
        paired = []
        for t in sorted({r['target'] for r in recalls}):
            a,b=STUDY_MODELS[:2]
            for metric in ('last','unique','exact'):
                diffs=[]
                for seed in sorted({r['chat'] for r in recalls if r['target']==t}):
                    def by_model(m):
                        return {(r['place'],r['box'],r['code']):r[metric] for r in recalls
                                if (r['model'],r['target'],r['chat'])==(m,t,seed)}
                    x,y=by_model(a),by_model(b)
                    if len(x)==10 and x.keys()==y.keys():
                        diffs.append(sum(y.values())-sum(x.values()))
                if diffs:
                    paired.append(dict(target=t,metric=metric,paired_chats=len(diffs),
                        lfm_wins=sum(d<0 for d in diffs),ties=diffs.count(0),
                        qwen35_wins=sum(d>0 for d in diffs),qwen35_minus_lfm_pp=round(10*sum(diffs)/len(diffs),2)))
        table("Matched chats", "paired.csv", paired)
    (folder/'table.md').write_text("\n".join(lines)+"\n",encoding="utf-8")


def follow_chat(host, model, msgs, ctx, budget):
    body = dict(model=model, messages=msgs, stream=False, think=False, keep_alive="10m",
                options=dict(num_ctx=ctx,num_predict=budget,temperature=0,seed=1))
    req = urllib.request.Request(host+"/api/chat",json.dumps(body).encode(),{"Content-Type":"application/json"})
    start=time.perf_counter()
    try:
        with urllib.request.urlopen(req,timeout=1800) as res:
            data=json.load(res)
    except urllib.error.HTTPError as exc:
        sys.exit(f"{model}: {exc.read().decode(errors='replace')[:450]}")
    wall=round(time.perf_counter()-start,4)
    if data.get('error') or not data.get('done') or not data.get('prompt_eval_count'):
        sys.exit(f"Incomplete Ollama response for {model}: {str(data)[:250]}")
    msg=data['message']
    if msg.get('thinking'):
        sys.exit(f"{model} returned thinking despite think=false. Check the tag.")
    size=data['prompt_eval_count']
    if size+budget+50>ctx:
        sys.exit(f"Insufficient context headroom for {model}: {size} + {budget} in {ctx}. Excluding trial.")
    return dict(prompt_tokens=size, cached=data.get('prompt_eval_cached_count'),
                read_s=round(data['prompt_eval_duration']/1e9,6),wall_s=wall,
                load_s=data.get('load_duration',0)/1e9, written=data.get('eval_count'),
                reason=data.get('done_reason'),text=msg.get('content',''),
                prompt_hash=hashlib.sha256(json.dumps(msgs).encode()).hexdigest())


def cache_block(call, target, edition, repeats):
    # Keep the handbook identical within a block. Only its fixed-width ID
    # changes across blocks to invalidate checkpoints left from the last block.
    book=handbook(str(edition),90)+"\n"
    def send(s):
        return call([dict(role="user",content=book+s)],16)
    # Measure the template overhead with a different edition to avoid creating
    # a cache checkpoint right at the handbook/email boundary in the test.
    blank=call([dict(role='user',content=handbook(str(edition+100),90)+"\n")],16)
    base=blank['prompt_tokens']
    out=[dict(phase='baseline',**blank)]
    # Fit one natural email to the target by trimming its tail. The same
    # character count is used for all variants. Report actual, not nominal, sizes.
    full=email(20,120)
    n=round(target*4)
    for i in range(5):
        probe=call([dict(role='user',content=handbook(str(edition+200+i),90)+"\n"+full[:n])],16)
        actual=probe['prompt_tokens']-base
        out.append(dict(phase='calibrate',delta=actual,**probe))
        if abs(actual-target)<=2:
            break
        n=max(1,min(len(full),round(n*target/max(1,actual))))
    prev=None
    for i in range(repeats+2):
        phase='prime' if i==0 else 'short' if i==repeats+1 else 'repeat'
        s="What is the return period for a lamp?" if phase=='short' else email(20+i,120)[:n]
        r=send(s)
        c=r['cached']
        if c is None or not 0<=c<=r['prompt_tokens']:
            sys.exit("Need valid prompt_eval_cached_count. Missing cache telemetry cannot be treated as a miss.")
        delta=r['prompt_tokens']-base
        out.append(dict(phase=phase,prior=prev,delta=delta,chars=len(s),index=i,
                        pct=100*c/r['prompt_tokens'],**r))
        prev=delta
    return out


def study(args):
    mode=args.test
    smoke=args.smoke
    models=args.models or STUDY_MODELS
    targets=[4000] if smoke else [4000,16000,32000]
    lengths=[512,1536] if smoke else LENGTHS[:]
    random.Random(71).shuffle(lengths)
    seeds=range(1 if smoke else 8)
    repeats=2 if smoke else 5
    plan = ([(m,'sweep',t,100000+1000*i) for m in models for i,t in enumerate(lengths)]
            if mode in ('sweep','followup') else [])
    if mode in ('balanced','followup'):
        plan += [(m,'recall',t,j) for m in models for t in targets for j in seeds]
    version=post(args.host,'/api/version')['version']
    tags={m['name']:m['digest'] for m in post(args.host,'/api/tags')['models']}
    missing=[m for m in models if m not in tags]
    if missing:
        sys.exit("Missing local model tags: "+", ".join(missing))
    meta=dict(mode=mode,smoke=smoke,models={m:tags[m] for m in models},version=version,
              platform=platform.platform(),python=platform.python_version(),think=False,
              temperature=0,seed=1,targets=targets,lengths=lengths,repeats=repeats,
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    folder=args.resume or Path('results')/datetime.now().strftime('followup_%Y%m%d_%H%M%S_%f')
    manifest=folder/'settings.json'
    if args.resume:
        if json.loads(manifest.read_text())!=meta:
            sys.exit("Settings, model digests or script changed. Start a new folder.")
    else:
        folder.mkdir(parents=True)
        manifest.write_text(json.dumps(meta,indent=2))
        (folder/'blocks').mkdir()
    print("Results:",folder.resolve(),flush=True)
    print("Resume: python3 post_001.py --test",mode,"--models",*models,
          "--smoke" if smoke else "", "--resume",repr(str(folder)),flush=True)
    def path(k):
        return folder/'blocks'/f'{k:04}.json'
    rows=[]
    def refresh():
        with (folder/'raw.jsonl').open('w',encoding='utf-8') as f:
            for r in rows:
                print(json.dumps(r,ensure_ascii=False),file=f)
        report(folder,rows)
    for k in range(len(plan)):
        if path(k).exists():
            rows.extend(json.loads(path(k).read_text()))
    refresh()
    current=None
    for k,(m,kind,t,j) in enumerate(plan):
        if path(k).exists():
            continue
        if current!=(m,kind):
            if current:
                unload(args.host,current[0])
            current=m,kind
            ctx=8192 if kind=='sweep' else (8192 if smoke else 40960)
            limit=longest_context(args.host,m)
            if limit:
                ctx=min(limit,ctx)
            if kind=='recall' and not smoke and ctx<38000:
                sys.exit(f"{m} reports only {ctx} context. Do not compare truncated long chats.")
            def call(msgs,budget):
                return follow_chat(args.host,m,msgs,ctx,budget)
            call([dict(role='user',content="Say hi.")],4)
            ps=next((z for z in post(args.host,'/api/ps')['models'] if loaded(z,m)),{})
            actual=ps.get('context_length')
            if actual and actual<ctx:
                sys.exit(f"Ollama loaded {actual} context instead of {ctx}.")
            print(m,ps.get('runner','runner unknown'),'context',actual or f'{ctx} requested',flush=True)
        print(f"{k+1}/{len(plan)} {m} {kind} {t} block {j}",flush=True)
        if kind=='sweep':
            block=cache_block(call,t,j,repeats)
        else:
            chat,codes=long_chat(j,t)
            block=[]
            for place,(box,code) in enumerate(codes.items()):
                question=f"What is the code for the {box} box? Reply with only the number."
                r=call(chat+[dict(role='user',content=question)],1500)
                if r['reason'] not in ('stop','length'):
                    sys.exit("Cannot establish completion reason. Check your Ollama version.")
                score=score_answer(r['text'],code,r['reason']=='length')
                block.append(dict(place=place,chat=j,box=box,code=code,**score,**r))
                print('+' if score['last'] else '-',end='',flush=True)
            print()
        block=[dict(test=kind,model=m,target=t,block=j,ctx=ctx,engine=ps.get('runner'),
                    loaded_context=actual,**r) for r in block]
        tmp=path(k).with_suffix('.tmp')
        tmp.write_text(json.dumps(block))
        tmp.replace(path(k))
        rows.extend(block)
        refresh()
    if current:
        unload(args.host,current[0])
    print('Finished.',folder.resolve()/'table.md')


def audit(src):
    rows=[]
    for line in src.read_text().splitlines():
        r=json.loads(line)
        if r.get('test')=='recall' and r.get('think') is False and 'result' in r:
            rows.append({**r,**score_answer(r['text'],r['code'],r['result']=='cut off')})
    if not rows:
        sys.exit("No original thinking-off recall rows found.")
    if len({(r['model'],r['target'],r['chat'],r['place']) for r in rows})!=len(rows):
        sys.exit("Duplicate observations. Audit a single run.")
    folder=Path("results")/datetime.now().strftime("audit_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    report(folder,rows)
    print(folder.resolve()/'table.md')


def main():
    parser = argparse.ArgumentParser(description="Throughput 001: what LFM3's smaller memory buys and costs.")
    parser.add_argument("--test", choices=["all", "memory", "reuse", "recall", "sweep", "balanced", "followup"], default="all")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--runs", type=int, default=5, help="repeat requests per arrangement")
    parser.add_argument("--rules", type=int, default=90, help="handbook length")
    parser.add_argument("--words", type=int, default=16, help="tokens to write per answer")
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 8192, 16384, 32768])
    parser.add_argument("--max-gb", type=float, default=16, help="skip loads bigger than this")
    parser.add_argument("--chat-tokens", nargs="+", type=int, default=[4000, 16000, 32000],
                        help="chat lengths for the recall test")
    parser.add_argument("--chats", type=int, default=2, help="different chats per length in the recall test")
    parser.add_argument("--sentences", type=int, default=45,
                        help="length of the changing email in the reuse test (45 is about 1,000 tokens)")
    parser.add_argument("--think", action="store_true", help="let models think first in the recall test")
    parser.add_argument("--recommended", action="store_true",
                        help="use each maker's recommended settings in the recall test, not temperature 0")
    parser.add_argument("--tables", metavar="FOLDER", help="rebuild tables from an earlier run, without testing")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--smoke",action="store_true",help="small setup check for the new studies")
    parser.add_argument("--audit",type=Path,help="score one old raw.jsonl offline")
    parser.add_argument("--resume",type=Path,help="resume a follow-up results directory")
    args = parser.parse_args()
    if args.audit:
        return audit(args.audit)
    if args.test in ("followup","sweep","balanced"):
        bad=[a for a in sys.argv[1:] if a.startswith("--") and a.split("=")[0] not in
             ("--test","--host","--smoke","--resume","--models")]
        if bad:
            parser.error("Study settings are fixed. Remove " + ", ".join(bad))
        try:
            return study(args)
        except urllib.error.HTTPError as exc:
            sys.exit(f"Ollama: {exc.read().decode(errors='replace')[:400]}")
        except (urllib.error.URLError,TimeoutError,ConnectionError) as exc:
            sys.exit(f"Check that Ollama is running at {args.host}. {exc}")
        except KeyboardInterrupt:
            sys.exit("Interrupted. Completed blocks are saved. Use the printed resume command.")
    if args.smoke or args.resume:
        parser.error("--smoke and --resume require --test followup, sweep or balanced")
    args.models=args.models or ["qwen3:1.7b","lfm3:1.7b-q4_K_M"]
    if args.runs < 2 or args.chats < 1:
        sys.exit("--runs must be at least 2 and --chats at least 1.")
    args.contexts = sorted(set(args.contexts))
    if args.tables:
        return rebuild(args)
    try:
        version = post(args.host, "/api/version").get("version", "unknown")
    except urllib.error.URLError as exc:
        sys.exit(f"Cannot reach Ollama at {args.host} ({exc.reason}). Start the Ollama app first.")

    folder = Path("results") / f"{datetime.now():%Y-%m-%d_%H%M%S_%f}"
    folder.mkdir(parents=True)

    def save(row):
        with open(folder / "raw.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saving to {folder}")
    if args.test in ("all", "recall") and not args.think:
        check_no_thinking(args)
    parts = [f"Ollama {version}, {datetime.now():%Y-%m-%d %H:%M}"]

    def add(table):  # written after every test, so stopping early loses nothing finished
        parts.append(table)
        (folder / "table.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    if args.test in ("all", "memory"):
        add(memory_table(memory_test(args, save), args))
    if args.test in ("all", "reuse"):
        add(reuse_table(reuse_test(args, folder, save), args))
    if args.test in ("all", "recall"):
        add(recall_table(recall_test(args, save), args))
    result = "\n\n".join(parts)
    print(f"\n{result}\n\nSaved to {folder}")


if __name__ == "__main__":
    main()

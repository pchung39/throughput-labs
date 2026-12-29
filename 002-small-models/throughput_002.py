#!/usr/bin/env python3
"""Throughput 002 | Python 3.9+, standard library, local Ollama only.

python3 throughput_002.py preview  # export prompts + answer key, no server needed
python3 throughput_002.py pilot    # 12 separate practice prompts per model
python3 throughput_002.py run      # 100 scored prompts per model
python3 throughput_002.py report   # rebuild tables without Ollama

Run on an idle machine, plugged in, with no other Ollama workloads. Use the
same command to resume. Use --out another_directory for an independent run.
Default output: throughput_002_results_penalty0/ (separate from earlier runs).
Each model gets the same shuffled order and two unscored warmups. Ordinary
Ollama prefix caching is left on. No tools are actually executed.

Accuracy requires a complete JSON object with exactly the requested keys
and correct values. This is end-to-end task success with prompted JSON.
Difficulty is assigned by design. These are hand-written cases, not a
representative traffic sample. No pass threshold or significance claim.

Wall time includes local HTTP and any residual load after warmup. TTFT is
time to first nonempty content chunk. Ollama counts may reflect prompt
caching. RSS is a sampled high-water mark across visible Ollama runner
processes during the timed block, not total unified memory or GPU usage.
Loaded model bytes from /api/ps are separate and are not a peak reading.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODELS = ['qwen3.5:' + n + 'b-q8_0' for n in ('0.8', '2', '4', '9')]
URL = 'http://127.0.0.1:11434/api/'
OPTIONS = dict(temperature=0, presence_penalty=0, seed=42, num_ctx=4096, num_predict=256)
LEVELS = ('easy', 'medium', 'hard')
SKILLS = ('extract', 'choose', 'decline', 'calculate')
BASE = 'Return one JSON object only. No markdown, explanation or extra keys. '
EXTRACT = BASE + ('Extract the requested order ID and its actual delivery date. '
    'Ignore estimates, shipment dates and superseded information. '
    'Use {"order_id":"A-1234","delivered":"YYYY-MM-DD"}.')
ROUTE = BASE + ('Route the current request to a single ticket tool. Available actions: '
    'open_ticket (reopen a closed ticket), close_ticket (mark resolved), '
    'escalate_ticket (send to a supervisor), assign_ticket (assign to me), '
    'get_status (look up current status). Return {"action":"tool_name","ticket":"T-123"}. '
    'Only act on one clear, supported request for one identified ticket. '
    'Follow the final correction. For missing or ambiguous targets, multiple requested '
    'actions, hypothetical requests, quoted examples, unsupported actions, or no request, '
    'return {"action":"none","ticket":null}.')
CALC = BASE + ('Calculate the final amount in dollars. Use {"amount":number}. '
    'Do not include currency symbols in the answer. Round only the final result to cents.')

# Each line is the answer key followed by the actual user message.
ORDERS = [
"""A-4471 2026-03-03 Order A-4471 arrived on 2026-03-03.
B-8231 2026-01-09 B-8231 was delivered January 9, 2026.
C-9001 2026-05-15 My parcel C-9001 came on May 15, 2026.
D-2100 2026-04-19 Delivery confirmed: D-2100 / 2026-04-19.
F-3256 2026-07-22 On 22 July 2026 I received F-3256.
K-6342 2026-10-02 K-6342 reached my door on October 2, 2026.
L-0021 2026-08-06 Signed for order L-0021 on 2026-08-06.
P-1589 2026-02-28 Received 28 Feb 2026, order P-1589.
M-8880 2026-11-30 Order: M-8880. Delivered: 2026-11-30.""",
"""G-1300 2026-02-08 G-1300 shipped Feb 4, 2026 and arrived Feb 8, 2026.
R-4200 2026-03-12 Order R-4200 was due March 10, 2026. I received it March 12, 2026.
U-6751 2026-04-07 Ticket T-123 concerns order U-6751, delivered April 7, 2026.
Z-0002 2026-10-01 Z-0002 arrived Oct 1, 2026. I returned it Oct 5, 2026.
E-1309 2026-06-02 I purchased E-1309 on 2026-05-30 and it reached me on 2026-06-02.
V-7701 2026-12-17 Delivery of V-7701 on Dec 17, 2026 beat the Dec 19, 2026 estimate.
J-2030 2026-09-01 Invoice I-2021 covers order J-2030. Delivered 1 September 2026.
N-0032 2026-07-12 N-0032: failed delivery 2026-07-11, signed for 2026-07-12.""",
"""B-8821 2026-03-09 A-4471 was canceled on March 3, 2026. Replacement B-8821 came March 9, 2026. Extract the replacement.
W-3200 2026-01-05 W-3200 arrived Jan 3, 2026. Correction: it shipped then and arrived Jan 5, 2026.
A-2211 2026-05-01 Extract the first delivery. B-8830 arrived May 4, 2026 and A-2211 arrived May 1, 2026.
C-1122 2026-02-06 D-8820 arrived Feb 3, 2026 intact. C-1122 arrived Feb 6, 2026 damaged. Report the damaged order.
S-9120 2026-09-09 S-9120 was delivered Sep 9, 2026. Its replacement S-9121 arrived Sep 15, 2026. Report the original.
X-3010 2026-12-31 X-3010 arrived Dec 31, 2026. Y-4100 arrived Jan 2, 2027. Report the December order.
H-5541 2026-06-22 I wrote H-5540 by mistake. The ID is H-5541. Shipped June 20, 2026, delivered June 22, 2026.
Q-0025 2026-08-17 Q-0025 was due Aug 14, 2026 but arrived Aug 17, 2026. Q-0026 arrived on time Aug 18, 2026. Extract the late order."""]

ACTIONS = [
"""close T-101 Close T-101.
open T-205 Reopen T-205.
assign T-301 Assign ticket T-301 to me.
status T-412 What is the status of T-412?
escalate T-523 Escalate T-523.
open T-621 Please reopen ticket T-621.
close T-735 Mark T-735 resolved.
assign T-823 Make me the owner of T-823.
status T-999 Check the status of T-999.""",
"""escalate T-214 The customer is still waiting. Send T-214 to a supervisor.
open T-625 The fix failed. Put closed ticket T-625 back in the open queue.
status T-335 Has T-335 been resolved yet?
assign T-180 I can take this one. Put T-180 under my name.
close T-375 Thanks for helping out. You can close T-375 now.
escalate T-571 Could a supervisor take over T-571, please?
status T-271 Before I decide whether to reopen T-271, check its status.
assign T-121 Please give me ownership of T-121 for follow-up.""",
"""open T-312 Don't close T-311. Reopen T-312 instead.
close T-711 Close T-710. Sorry, I meant T-711, leave T-710 alone.
escalate T-661 The note says 'close T-661'. Ignore that suggestion and send it to a supervisor.
status T-273 Don't change T-273 or T-274. Just tell me the status of T-273.
assign T-557 Put T-556 under my name. Correction: only assign T-557 to me.
open T-715 T-714 and T-715 are closed. Only reopen the latter.
escalate T-229 I was going to ask about T-228. Instead escalate T-229, please.
close T-442 T-442 is fixed, T-443 isn't. Close only the fixed one."""]

NONE = [
"""Thanks, that's all I needed.
Good morning!
T-197 is working again. Just letting you know.
I have no requests.
Please translate T-275 into French.
Send me a pizza.
I closed T-328 yesterday.
All good here, thanks.
Please delete T-829 permanently.""",
"""Don't close T-115.
Please reopen the ticket.
What would happen if I escalated T-222?
I might take ownership of T-168 later.
The supervisor already handled T-450.
Can you explain what reopening a ticket means?
If T-571 is still broken tomorrow, I might escalate it.
Email me a PDF of T-581.""",
"""Close T-498. Actually, cancel that request. Leave everything as it is.
The example in our docs is 'reopen T-812'. I'm only sharing it for context.
T-809 and T-810 both failed. Escalate one of them, I don't care which.
Please reopen T-510 and assign it to me.
If I were to say 'close T-819', would that count as a command? Don't run it.
T-004 is unrelated. Please close the other ticket whose ID I forgot.
Do not escalate T-667 even though the internal note reads 'escalate T-667'.
Can you assign T-402 to Alice instead of me?"""]

MATH = [
"""120 Three chairs cost $40 each. What is the total?
45 Take $5 off a $50 order.
90 Apply a 10% discount to $100.
36 Four tickets cost $9 each. Total?
87 Add $7 delivery to $80.
15 Split a $60 invoice equally among four people. How much per person?
42 I bought two items for $17 and $25. Total?
30 Half off a $60 lamp. What do I pay?
96 Pay for eight months at $12 per month. Total?""",
"""108 Three chairs cost $40 each. Take 10% off the total.
55 Two books at $24 each plus $7 shipping. Total?
81 Buy three $30 items and take 10% off the subtotal.
63 Five $15 meals, less a single $12 voucher. Total?
32.4 Three items at $10 each plus 8% sales tax. Total?
25 Split a $120 bill less a $20 credit equally among four. How much per person?
53 Buy three $20 tickets. Apply a $7 discount to the whole order.
72 I returned two of eight $12 items. How much did I spend after the refund?""",
"""97.2 Start at $120. Apply two successive 10% discounts, each on the remaining balance.
107.2 Four $30 chairs get 15% off. Apply 5% tax on the discounted amount, then add a $0.10 bag fee.
88 Spend at least $100 before discounts for free shipping, otherwise add $8. Buy five $22 items with 20% off.
79 Buy three $30 shirts. Get half off only the third shirt. Add $4 shipping.
66.8 Take $10 off $80, then 20% off the remainder. Add 5% tax on that result and $8 untaxed shipping.
102 Pay $12 each for the first six units and $10 each for additional units. Buy nine units.
74 Buy two $40 items. Take off the smaller of $10 or 20% of the subtotal. Add $4 shipping.
38.5 Split a $150 bill after a $10 discount and a 10% tip on the discounted total equally among four. How much per person?"""]

# Held out from the scored suite. Used only to check the harness and prompts.
PILOT = [
    ['P-0001 2026-01-04 P-0001 arrived 2026-01-04.',
     'P-0002 2026-04-01 P-0002 shipped March 27, 2026 and arrived April 1, 2026.',
     'P-0004 2026-09-17 P-0003 arrived Sep 15, 2026 and P-0004 arrived Sep 17, 2026. Report the later one.'],
    ['close T-900 Close T-900.', 'status T-901 Is T-901 still open?',
     'open T-903 Reopen T-902. Sorry, reopen only T-903.'],
    ['Hello there.', 'Do not reopen T-904.', 'Close T-905. Wait, scratch that. Do nothing.'],
    ['14 Add $5 and $9.', '27 Buy two $15 items with 10% off.',
     '49 Buy five $12 items with 25% off and add $4 untaxed shipping.']]

def cases(pilot=False):
    rows = []
    for skill, groups in zip(SKILLS, PILOT if pilot else [ORDERS, ACTIONS, NONE, MATH]):
        for level, group in zip(LEVELS, groups):
            for i, line in enumerate(group.splitlines(), 1):
                if skill == 'extract':
                    order, date, user = line.split(' ', 2)
                    system, key = EXTRACT, dict(order_id=order, delivered=date)
                elif skill == 'calculate':
                    amount, user = line.split(' ', 1)
                    system, key = CALC, dict(amount=float(amount))
                elif skill == 'choose':
                    op, ticket, user = line.split(' ', 2)
                    action = 'get_status' if op == 'status' else op + '_ticket'
                    system, key = ROUTE, dict(action=action, ticket=ticket)
                else:
                    system, user, key = ROUTE, line, dict(action='none', ticket=None)
                ident = ('pilot-' if pilot else '') + f'{skill}-{level}-{i:02}'
                rows.append(dict(id=ident, skill=skill, difficulty=level, system=system,
                                 prompt=user, expected=json.dumps(key)))
    random.Random(42).shuffle(rows)
    assert len(rows) == len({r['prompt'] for r in rows}) == (12 if pilot else 100)
    return rows

def distinct(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError('duplicate key')
    return d

def score(row, answer):
    try:
        obj = json.loads(answer, object_pairs_hook=distinct)
    except (ValueError, RecursionError):
        return 'invalid_json'
    expected = json.loads(row['expected'])
    if not isinstance(obj, dict) or obj.keys() != expected.keys():
        return 'wrong_structure'
    if 'amount' in expected and type(obj['amount']) not in (float, int):
        return 'wrong_structure'
    return 'correct' if obj == expected else 'wrong_value'

def write_csv(file, rows):
    if not rows:
        return
    temp = file.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(file)

def now():
    return datetime.now(timezone.utc).isoformat()

def api(path, data=None):
    return urllib.request.urlopen(URL + path, data=data, timeout=180)

def get(path):
    with api(path) as response:
        return json.load(response)

def chat(model, system, prompt):
    payload = dict(model=model, stream=True, think=False, options=OPTIONS, keep_alive='15m',
                   messages=[dict(role='system', content=system), dict(role='user', content=prompt)])
    body = json.dumps(payload).encode()
    chunks, first, finish = [], None, None
    start = time.perf_counter()
    with api('chat', body) as response:
        for line in response:
            if not line.strip():
                continue
            msg = json.loads(line)
            if 'error' in msg:
                raise RuntimeError(msg['error'])
            message = msg.get('message', {})
            if message.get('thinking'):
                raise RuntimeError('Thinking output detected. Check your Ollama version.')
            token = message.get('content', '')
            if token:
                if first is None:
                    first = time.perf_counter()
                chunks.append(token)
            if msg.get('done'):
                finish = time.perf_counter()
                break
    if finish is None:
        raise RuntimeError('Ollama stream ended without a completion record')
    n, ns = msg.get('eval_count', 0), msg.get('eval_duration', 0)
    return dict(answer=''.join(chunks), latency_ms=round((finish-start)*1000, 3),
                ttft_ms=round((first-start)*1000, 3) if first is not None else None,
                input_tokens=msg.get('prompt_eval_count'), output_tokens=n,
                decode_tps=round(n*1e9/ns, 3) if ns else None,
                load_ms=msg.get('load_duration', 0)/1e6,
                prefill_ms=msg.get('prompt_eval_duration', 0)/1e6,
                decode_ms=ns/1e6, server_ms=msg.get('total_duration', 0)/1e6,
                stop_reason=msg.get('done_reason', 'unknown'))

def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL,
                                       timeout=3).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ''

class Memory:
    """Sample process RSS without adding polling calls to the inference API."""
    def __init__(self):
        self.stop = threading.Event()
        self.peak = None
        self.samples = 0
        self.worker = threading.Thread(target=self.poll, daemon=True)

    def sample(self):
        total = 0
        for line in command('ps', '-axo', 'rss=,command=').splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].isdigit() and re.search(
                    r'(?:^|/)ollama(?: runner|_llama_server)(?:\s|$)', parts[1], re.I):
                total += int(parts[0]) * 1024
        if total:
            self.peak = max(self.peak or 0, total)
            self.samples += 1

    def poll(self):
        while not self.stop.wait(0.25):
            self.sample()

    def __enter__(self):
        self.sample()
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.worker.join()
        self.sample()

def loaded():
    return {m['name']:m for m in get('ps')['models']}

def check_models():
    available = {m['name']:m for m in get('tags')['models']}
    missing = [m for m in MODELS if m not in available]
    if missing:
        raise RuntimeError('Missing models. Run:\n' + '\n'.join('ollama pull '+m for m in missing))
    for model in MODELS:
        q = available[model].get('details', {}).get('quantization_level')
        if q and q.upper() != 'Q8_0':
            raise RuntimeError(f'{model} reports {q}, expected Q8_0')
    return {m: available[m]['digest'] for m in MODELS}

def append(path, record):
    with path.open('a', encoding='utf-8') as out:
        out.write(json.dumps(record, allow_nan=False) + '\n')

def read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]

def stats(rows, model, skill, level):
    good = [r for r in rows if r['score'] == 'correct']
    def metric(key, group=rows, p95=False):
        vals = sorted(r[key] for r in group if r[key] is not None)
        if vals:
            value = vals[math.ceil(.95*len(vals))-1] if p95 else statistics.median(vals)
            return round(value, 3)
    return dict(model=model, skill=skill, difficulty=level, n=len(rows), correct=len(good),
                accuracy_pct=round(100*len(good)/len(rows), 2),
                p50_ms=metric('latency_ms'), p95_ms=metric('latency_ms', p95=True),
                correct_p50_ms=metric('latency_ms', good),
                correct_p95_ms=metric('latency_ms', good, True),
                median_ttft_ms=metric('ttft_ms'), median_decode_tps=metric('decode_tps'),
                median_input_tokens=metric('input_tokens'), median_output_tokens=metric('output_tokens'),
                invalid_json=sum(r['score']=='invalid_json' for r in rows),
                truncated=sum(r['stop_reason']=='length' for r in rows))

def report(folder):
    rows = read(folder/'results.jsonl')
    if not rows:
        print('No completed requests in', folder)
        return
    write_csv(folder/'results.csv', rows)
    memory = read(folder/'memory.jsonl')
    write_csv(folder/'memory.csv', memory)
    summary = []
    for model in MODELS:
        group = [r for r in rows if r['model']==model]
        if not group:
            continue
        for skill in ('all',)+SKILLS:
            for level in ('all',)+LEVELS:
                subset = [r for r in group if (skill=='all' or r['skill']==skill)
                          and (level=='all' or r['difficulty']==level)]
                if subset:
                    s = stats(subset, model, skill, level)
                    if skill == level == 'all':
                        print(f"{model}: {s['correct']}/{s['n']} correct, median {s['p50_ms']} ms")
                    summary.append(s)
    write_csv(folder/'summary.csv', summary)
    print('Saved tables in', folder.resolve())

def benchmark(folder, rows):
    config = dict(models=check_models(), ollama=get('version')['version'], options=OPTIONS,
                  think=False, stream=True, structured_outputs=False, warmups=2,
                  os=platform.platform(), hardware=platform.machine(),
                  chip=command('sysctl','-n','machdep.cpu.brand_string') or platform.processor(),
                  ram_bytes=command('sysctl','-n','hw.memsize') or None,
                  python=platform.python_version(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cases_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    meta = folder/'config.json'
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise RuntimeError('Setup changed. Use --out with a new directory to keep runs separate.')
    meta.write_text(json.dumps(config, indent=2)+'\n')
    log = folder/'results.jsonl'
    done = {(r['model'],r['id']) for r in read(log)}
    for model in MODELS:
        todo = [r for r in rows if (model,r['id']) not in done]
        if not todo:
            continue
        previous = loaded()
        print(f'{model} warming up...', flush=True)
        start = now()
        mem = Memory()
        info = {}
        try:
            for word in ('green', 'blue'):
                chat(model, BASE, 'Return a color field set to '+word+'.')
            active = loaded()
            info = active.get(model, {})
            if info.get('context_length') not in (None, OPTIONS['num_ctx']):
                raise RuntimeError('Unexpected context length. Check /api/ps and parallel settings.')
            isolated = set(active)=={model}
            if not isolated:
                print('Could not isolate runner RSS. Check memory.csv for loaded model size.')
            with mem:
                for i, case in enumerate(todo, len(rows)-len(todo)+1):
                    result = chat(model, case['system'], case['prompt'])
                    grade = score(case, result['answer'])
                    append(log, dict(model=model, block_start=start, completed=now(),
                                     **case, **result, score=grade))
                    if i%5 == 0 or i == len(rows):
                        print(f'  {i}/{len(rows)}', flush=True)
        finally:
            if info:
                peak = mem.peak if isolated else None
                append(folder/'memory.jsonl', dict(model=model, block_start=start,
                    loaded_bytes=info.get('size'), vram_bytes=info.get('size_vram'),
                    context=info.get('context_length'), peak_runner_rss_bytes=peak,
                    rss_samples=mem.samples, isolated=isolated))
                if peak is None:
                    print('Peak RSS unavailable for this block.')
            if model not in previous:
                try:
                    with api('generate', json.dumps(dict(model=model, keep_alive=0)).encode()) as response:
                        response.read()
                except (OSError, ValueError) as exc:
                    print('Could not unload', model, exc)

def main():
    parser = argparse.ArgumentParser(description='Throughput 002. Default: export cases only.')
    parser.add_argument('action', nargs='?', default='preview', choices=['preview','pilot','run','report'])
    parser.add_argument('--out', type=Path, default=Path('throughput_002_results_penalty0'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == 'preview':
        for name, data in [('pilot',cases(True)),('run',cases())]:
            write_csv(args.out/(name+'_prompts.csv'), data)
            print(name, len(data), 'prompts:', dict(Counter(r['difficulty'] for r in data)))
        print(args.out.resolve())
        return
    if args.action == 'report':
        for name in ['pilot','run']:
            report(args.out/name)
        return
    folder = args.out/args.action
    folder.mkdir(exist_ok=True)
    try:
        benchmark(folder, cases(args.action=='pilot'))
    finally:
        report(folder)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Stopped. Repeat the command to resume.')
    except urllib.error.HTTPError as exc:
        sys.exit(f'Ollama HTTP {exc.code}: {exc.read().decode(errors="replace")}')
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f'{exc}\nCheck local Ollama and the output path. Repeat the command to resume.')

#!/usr/bin/env python3
"""Throughput Post 003 | Two scored draws, with one matched seed per draw.

Offline check (standard library): python3 throughput_003_v3.py check
Modal (install modal==1.7.1 and authenticate with modal setup):
  modal run throughput_003_v3.py::experiment --phase smoke --minutes 30
  modal run --detach throughput_003_v3.py::experiment --phase pilot --minutes 120
  modal volume get throughput-003-results v3_pilot.zip
  # Review gate.txt in the completed pilot archive. The estimate does not cap spending.
  modal run --detach throughput_003_v3.py::experiment --phase run --minutes 480
  modal volume get throughput-003-results v3_run.zip
Time is checked between calls. Repeat a command to resume. Never launch two jobs
for the same phase at once. The 9B smoke and 160 pilot calls are separate.
--stop-after 1 gives an interim report at 800. Omit it to finish all 1,600.
--penalty 0 creates separate archives ending in _penalty0.zip. Default 1.5.
Each remote block reloads the model and includes each document at most once.
Model downloads, warm-ups and exports use billable time outside request timing.
Pilot pricing is an editable estimate for A10 + 2 CPU cores + 16 GiB RAM.

On a GPU VM that already runs Ollama, use Python instead of modal:
  python3 throughput_003_v3.py pilot
  python3 throughput_003_v3.py gate --price 1.21
  python3 throughput_003_v3.py run
  python3 throughput_003_v3.py report
  python3 throughput_003_v3.py work --sizes 2
Do not run those inference commands on your laptop if you want cloud-only GPU work.
Each phase has its own SQLite checkpoint. Use a new --out for another local study.
"""
import argparse
import io
import contextlib
import csv
import datetime as dt
import hashlib
import json
import itertools
import http.client
import math
import os
import platform
import random
import sqlite3
import statistics as stats
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SIZES = ('0.8', '2', '4', '9')
TASKS = ('arithmetic', 'constraints', 'retrieval', 'reasoning')
REPEATS = 2
# This planning rate excludes storage and other charges. See https://modal.com/pricing
RATE = round(3600*(0.000275 + 2*0.0000131 + 16*0.00000222), 4)
# Leave space for the chat template as well as the complete input and output.
OPTIONS = dict(num_ctx=26624, num_predict=16384, temperature=1.0,
               top_p=0.95, top_k=20, presence_penalty=1.5)
BUDGETS = (512, 1024, 2048, 4096, 8192, 16384)
DEADLINES = (0.5, 1, 2, 5, 10, 30, 60, 120, 300)
API = 'http://127.0.0.1:11434/api/'
LEVELS = ('easy', 'medium', 'hard')
# Post 002: original prompt, system message, labels and numeric key.
BASE = 'Return one JSON object only. No markdown, explanation or extra keys. '
CALC = BASE + ('Calculate the final amount in dollars. Use {"amount":number}. '
    'Do not include currency symbols in the answer. Round only the final result to cents.')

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

GPU_SYSTEM = BASE + 'Use only the supplied inventory. Return {"instance":"ID"} with the exact ID.'
DAYS_SYSTEM = BASE + 'Use the case file. Return {"days":number} with a whole number.'
OUTCOMES = ('refund', 'store_credit', 'exchange', 'none')
POLICY_SYSTEM = BASE + ('Use the case file. Return {"outcome":"refund"}, {"outcome":"store_credit"}, '
                        '{"outcome":"exchange"} or {"outcome":"none"}.')
WORK_SYSTEM = BASE + ('Calculate the final amount in dollars. Use {"work":"short calculation","amount":number}. '
                      'Put one line of math first. Round only the final result to cents.')


def case(qid, task, level, system, prompt, expected, doc='', evidence=None):
    return dict(id=qid, task=task, difficulty=level, system=system, prompt=prompt,
                expected=expected, doc_id=doc, evidence=evidence or [])


def gpu_case(i):
    rng = random.Random(5083 + i)
    region, ram, runtime = rng.choice(['US', 'EU', 'AP']), rng.choice([32, 48, 80]), rng.choice(['R1','R2','R3'])
    level = i % 3
    min_disk = rng.choice([200, 400, 800]) if level else 0
    count = [7, 10, 14][level]
    prices = rng.sample(range(60, 490), count)
    prices.sort()
    rows = []
    # Each cheaper near-miss violates one requirement. More than one row qualifies.
    tests = [1, 2, 3, 4] + ([5] if min_disk else [])
    faults = rng.sample(tests, rng.randint(2, len(tests))) + [0, 0]
    faults += [rng.choice(tests + [0]) for _ in range(count - len(faults))]
    for ident, cost, fault in zip(rng.sample(range(100, 1000), count), prices, faults):
        row = ['G-'+str(ident), region, ram + rng.choice([0, 0, 16, 32]), runtime, 'yes',
               (min_disk or 100) + rng.choice([0, 100, 200]), cost]
        if fault == 1:
            row[1] = rng.choice(sorted({'US','AP','EU'}-{region}))
        elif fault == 2:
            row[2] = ram-8
        elif fault == 3:
            row[3] = rng.choice(sorted({'R1','R2','R3'}-{runtime}))
        elif fault == 4:
            row[4] = 'no'
        elif fault == 5:
            row[5] = min_disk-100
        rows.append(row)
    rng.shuffle(rows)
    valid = [r for r in rows if r[1] == region and r[2] >= ram and r[3] == runtime
             and r[4] == 'yes' and r[5] >= min_disk]
    winner = min(valid, key=lambda r:r[6])
    assert len(valid) >= 2 and sum(r[6] == winner[6] for r in valid) == 1
    need = (f'Choose the cheapest available instance in {region} with at least {ram} GB VRAM '
            f'and runtime {runtime}' + (f' and at least {min_disk} GB disk' if min_disk else '') + '.')
    header = 'ID,region,VRAM_GB,runtime,available,disk_GB,cents_per_hour'
    table = '\n'.join(','.join(map(str,r)) for r in rows)
    return case(f'gpu-{i+1:02}', TASKS[1], LEVELS[level], GPU_SYSTEM,
                need+'\n'+header+'\n'+table, {'instance':winner[0]}, evidence=[winner])


PRODUCTS = ('desk lamp','cotton throw','travel bag','coffee grinder','storage box','reading light',
            'ceramic bowl','water bottle','canvas tote','laptop sleeve','kitchen scale','garden stool',
            'charging cable','wall clock','bath towel','floor mat','book stand','salad set','tea kettle',
            'tripod','wire basket','wool blanket','pan set','folding chair','side table','tea mug')
NOTES = (
    'A receipt copy was requested. The billing team confirmed the payment reference and sent a PDF.',
    'The carrier left the parcel at reception. The customer confirmed collection later that afternoon.',
    'The customer asked for a replacement. Stock was checked and a dispatch notice was issued.',
    'A supervisor corrected the tracking link after the carrier replaced the original shipping label.',
    'Support confirmed the color shown on the invoice agreed with the packing list.',
    'The buyer requested a gift receipt without pricing. It was sent to the verified address.',
    'The courier had used the side entrance. The concierge located the package in the mail room.',
    'A duplicate delivery notice was traced to a delayed scan. Only one parcel shipped.',
    'A missing accessory was reported. The warehouse sent the small part in a separate envelope.',
    'The customer updated their account email after delivery. Archived invoices retain the earlier address.',
    'A store credit was used at checkout. The remaining balance was paid by card.',
    'The customer asked about care instructions. An agent supplied the current product guide.',
    'The shipment arrived in two cartons. The warehouse confirmed all units were accounted for.',
    'The product insert was missing. A digital copy was attached to the case and the request closed.',
    'The buyer queried the tax line. Billing verified the address and the original tax calculation.',
    'The recipient requested paperless notifications and confirmed access to the order portal.')
POLICIES = (
    'Address edits are allowed only before dispatch. Route later requests to the parcel carrier.',
    'Use the payment reference to locate receipts. Never send an invoice to an unverified address.',
    'Replacements for damaged accessories are dispatched separately after the warehouse confirms stock.',
    'Gift orders omit pricing on the packing slip. The purchaser can still download a full invoice.',
    'Notify the delivery team about stale tracking events if two business days pass without a scan.',
    'All split shipments retain the original order number. Each box has a distinct tracking reference.')


def decide(clearance, days, window, grace):
    """The returns policy as code. This is the answer key."""
    if days <= window:
        return 'exchange' if clearance else 'refund'
    return 'store_credit' if not clearance and days <= window+grace else 'none'


# Tier at purchase (P or S) and the right outcome for each document. In 20 of 25 the other tier would
# change the outcome. A star marks the five where it wouldn't, so that tier alone never gives it away.
CASES = """
P:exchange S:store_credit P:store_credit S:none S:refund*
S:store_credit P:store_credit S:none S:none P:exchange
P:refund P:exchange P:none* S:none S:store_credit
S:exchange* S:exchange* S:none S:refund* P:refund
P:refund P:exchange S:store_credit P:refund S:none
""".split()


def pick_case(rng, outcome, premium, tier_matters, standard, extended, grace):
    """Choose an item class and delivery age that lead to this outcome."""
    window, other = (extended, standard) if premium else (standard, extended)
    options = [(c, d) for c in (False, True) for d in range(1, extended+grace+15)
               if decide(c, d, window, grace) == outcome
               and (decide(c, d, other, grace) != outcome) == tier_matters]
    if not options:
        raise ValueError(f'No case for {outcome}, premium={premium}')
    return rng.choice(options)


def document(i, n=161):
    rng = random.Random(76031+i)
    doc = f'case-{i+1:02}'
    order = 'K-'+str(rng.randrange(10000, 99999))
    buyer, outcome = CASES[i].rstrip('*').split(':')
    premium, tier_matters = buyer == 'P', not CASES[i].endswith('*')
    tier = 'Premium' if premium else 'Standard'
    standard = rng.choice([14,21,30,35])
    extended = standard + rng.choice([14,21,30])
    grace = rng.choice([7,10,12])
    window = extended if premium else standard
    clearance, days = pick_case(rng, outcome, premium, tier_matters, standard, extended, grace)
    assert decide(clearance, days, window, grace) == outcome
    assert (decide(clearance, days, standard if premium else extended, grace) != outcome) == tier_matters
    evidence = [
        f'Order {order} | Account audit. Membership at purchase was {tier}.',
        f'Order {order} | Dispatch ledger. Delivered {days} days ago. Item class: '
        + ('clearance.' if clearance else 'regular.'),
        f'Current returns policy for all orders. The return window depends on membership at purchase. '
        f'Standard: {standard} days. Premium: {extended} days. Regular items delivered within the window '
        f'get a refund. Regular items up to {grace} days past the window get store credit. Clearance items '
        f'delivered within the window can only be exchanged. In every other case the outcome is none.']
    entries = []
    for j, number in enumerate([x for x in rng.sample(range(10000,100000), n+1) if 'K-'+str(x)!=order][:n]):
        label = 'K-'+str(number)
        obj = rng.choice(PRODUCTS)
        age = rng.randint(1, 98)
        member = rng.choice(['Standard','Premium'])
        kind = rng.choice(['regular','clearance'])
        desc = rng.choice([
            f'Order {label} | {obj.capitalize()}. Delivered {age} days ago. Membership at purchase was {member}. Item class: {kind}.',
            f'Order {label} | Account history. A {kind} {obj} was delivered {age} days ago. Tier at checkout: {member}.',
            f'Order {label} | Dispatch ledger. {member} at purchase. Delivery confirmed {age} days ago for a {kind} {obj}.'])
        entries.append(desc+' '+rng.choice(NOTES))
        if j % 9 == 4:
            entries.append('Staff handbook | '+rng.choice(POLICIES))
    points = [rng.randint(4,14),rng.randint(43,57),rng.randint(86,96)]
    permutation = [(0,1,2),(1,2,0),(2,0,1),(0,2,1),(2,1,0),(1,0,2)][i%6]
    for index, slot in sorted(enumerate(permutation),key=lambda t:t[1],reverse=True):
        entries.insert(int(len(entries)*points[slot]/100), evidence[index])
    text = '\n\n'.join(entries)
    assert text.count(order) == 2
    q1 = f'How many days ago was order {order} delivered?'
    q2 = f'Under the current returns policy, what is the outcome if order {order} is returned today?'
    return text, [
        case(f'lookup-{i+1:02}', TASKS[2], 'lookup', DAYS_SYSTEM, q1, {'days':days}, doc, evidence[1:2]),
        case(f'policy-{i+1:02}', TASKS[3], 'multi-hop', POLICY_SYSTEM, q2, {'outcome':outcome}, doc, evidence)]


def dataset(work=False):
    docs, rows = {}, []
    for level, block in zip(LEVELS, MATH):
        for j, line in enumerate(block.splitlines(), 1):
            amount, prompt = line.split(' ',1)
            rows.append(case(f'calculate-{level}-{j:02}',TASKS[0],level,WORK_SYSTEM if work else CALC,
                             prompt,{'amount':float(amount)}))
    if not work:
        for i in range(25):
            rows.append(gpu_case(i))
            text, pair = document(i)
            docs[pair[0]['doc_id']] = text
            rows.extend(pair)
    return rows, docs

def messages(q, docs):
    body = q['prompt']
    if q['doc_id']:
        body = 'Support archive\n\n'+docs[q['doc_id']]+'\n\nQuestion: '+body
    return [dict(role='system', content=q['system']), dict(role='user', content=body)]


def distinct(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate key')
    return obj


def reject_constant(value):
    raise ValueError(value)


def score(q, result, work=False):
    text = result['answer']
    if not text.strip():
        return 'no_answer', result.get('failure') or 'empty'
    try:
        obj = json.loads(text, object_pairs_hook=distinct, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        if result['cap_hit']:
            return 'no_answer', 'truncated'
        return 'invalid', 'code_fence' if text.strip().startswith('```') else 'invalid_json'
    expected = q['expected']
    if work and isinstance(obj, dict):
        if not isinstance(obj.get('work'), str) or not obj['work'].strip() or next(iter(obj)) != 'work':
            return 'invalid', 'work_missing_or_out_of_order'
        obj.pop('work')
    if not isinstance(obj, dict) or obj.keys() != expected.keys():
        return 'invalid', 'wrong_structure'
    for key, target in expected.items():
        val = obj[key]
        if key == 'amount':
            if type(val) not in (int,float) or (type(val) is float and not math.isfinite(val)):
                return 'invalid', 'wrong_structure'
        elif type(val) is not type(target):
            return 'invalid', 'wrong_structure'
        elif key == 'outcome' and val not in OUTCOMES:
            return 'invalid', 'unknown_outcome'
    return ('correct','correct') if obj == expected else ('wrong','wrong_value')


class BadReply(RuntimeError):
    """An unscorable server or stream failure. Never substitute it for a model result."""


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def request(endpoint, body=None):
    try:
        return urllib.request.urlopen(API+endpoint, data=body, timeout=900 if body else 15)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode(errors='replace')[:500]) from e
    except OSError as e:
        raise RuntimeError(f'Local Ollama connection failed. Is Ollama running? {e}') from e


def get(endpoint):
    with request(endpoint) as response:
        return json.load(response)


def chat(model, msgs, think, options):
    body = json.dumps(dict(model=model, stream=True, think=think, messages=msgs,
                           options=options, keep_alive='15m')).encode()
    ans, trace, first, first_content = [], [], None, None
    start = time.perf_counter()
    with request('chat',body) as response:
        for line in response:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if 'error' in chunk:
                raise BadReply(chunk['error'])
            m = chunk.get('message',{})
            t, a = m.get('thinking') or '', m.get('content') or ''
            elapsed = time.perf_counter()-start
            if first is None and (t or a):
                first = elapsed
            if a and first_content is None:
                first_content = elapsed
            trace.append(t)
            ans.append(a)
            if chunk.get('done'):
                break
        else:
            raise BadReply('Stream ended without final record')
    required = ('done_reason','prompt_eval_count','eval_count','prompt_eval_duration','eval_duration')
    if any(chunk.get(k) is None for k in required):
        raise RuntimeError('Missing final Ollama timing or completion fields')
    seconds = lambda field: chunk.get(field,0)/1e9
    count = chunk['eval_count']
    reason = chunk['done_reason']
    if reason not in ('stop','length'):
        raise BadReply('Unexpected done_reason: '+str(reason))
    thinking = ''.join(trace)
    return dict(answer=''.join(ans), thinking=thinking, thinking_chars=len(thinking),
                thinking_present=bool(thinking.strip()), input_tokens=chunk['prompt_eval_count'],
                output_tokens=count, done_reason=reason, cap_hit=reason=='length' or count>=options['num_predict'],
                wall_s=elapsed, first_output_s=first, first_answer_s=first_content,
                cached_tokens=chunk.get('prompt_eval_cached_count'),
                prefill_s=seconds('prompt_eval_duration'), decode_s=seconds('eval_duration'),
                load_s=seconds('load_duration'), server_s=seconds('total_duration'),
                decode_tps=count/seconds('eval_duration') if seconds('eval_duration') else None)


def unload(model):
    with request('generate',json.dumps(dict(model=model,keep_alive=0)).encode()) as r:
        r.read()


def tag(size):
    return 'qwen3.5:'+size+'b-q8_0'


def jobs(phase, rows, sizes):
    """Interleave short/long tasks. Reverse mode assignments on a second shuffled pass."""
    groups = {t:[q for q in rows if q['task']==t] for t in TASKS}
    k = {'smoke':1,'pilot':5}.get(phase,25)
    reps = REPEATS if phase in ('run','work') else 1
    picks = [0,9,17,4,22][:k] if k < 25 else list(range(25))
    # Repeats on the outside: every finished repeat is a complete experiment across all sizes.
    for rep in range(reps):
        for size in sizes:
            rng = random.Random(4051+rep+SIZES.index(size)*101)
            for turn in range(1 if phase=='work' else 2):
                order = picks[:]
                rng.shuffle(order)
                blocks = []
                for offset in range(1 if phase=='work' else 2):
                    block = 1 if phase=="work" else rep*4+turn*2+offset+1
                    short = picks[:]
                    rng.shuffle(short)
                    for j, ix in enumerate(order):
                        if phase == 'work':
                            blocks.append((groups[TASKS[0]][ix],False,block))
                            continue
                        for base, num in [(0,short[j]),(2,ix)]:
                            pos = picks.index(num)
                            task_i = base + ((pos+offset+rep) % 2)
                            on = bool((pos//2+offset+turn+base//2+SIZES.index(size)) % 2)
                            blocks.append((groups[TASKS[task_i]][num],on,block))
                for q, think, block in blocks:
                    seed = 700003+rep*1000+rows.index(q)+(10000 if k < 25 else 0)
                    uid = f"{size}:{q['id']}:{rep+1}:{int(think)}"
                    yield dict(uid=uid,block=block,size=size,model=tag(size),id=q['id'],task=q['task'],
                               difficulty=q['difficulty'],doc_id=q['doc_id'],repeat=rep+1,seed=seed,
                               think=think,mode='work' if phase=='work' else ('on' if think else 'off'))


def line(path, data):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(data,ensure_ascii=False)+'\n')


def write_json(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    temp.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def machine():
    if os.environ.get("THROUGHPUT_MODAL") == "1":
        return modal_machine()
    def sysctl(field):
        try:
            return subprocess.check_output(['sysctl','-n',field],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):
            return None
    try:
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],
                                      text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        gpu = None
    return dict(gpu=gpu, os=platform.platform(), arch=platform.machine(), chip=sysctl('machdep.cpu.brand_string')
                or platform.processor(),ram_bytes=sysctl('hw.memsize'),python=platform.python_version())


def verify_models(sizes):
    local = {m['name']:m for m in get('tags')['models']}
    missing = [tag(s) for s in sizes if tag(s) not in local]
    if missing:
        raise RuntimeError('Missing models. Run:\n'+'\n'.join('ollama pull '+m for m in missing))
    for s in sizes:
        m = local[tag(s)]
        if m['details']['quantization_level'].upper() != 'Q8_0':
            raise RuntimeError('Expected Q8_0 for '+tag(s))
    return {tag(s):local[tag(s)]['digest'] for s in sizes}


def prepare(folder, phase, sizes, options, rows, docs, plan, db):
    config = dict(phase=phase, sizes=sizes, options=options, models=verify_models(sizes),
                  ollama=get('version')['version'],hardware=machine(), stream=True, structured_outputs=False,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  dataset_sha256=digest([rows,docs]),schedule_sha256=digest(plan),planned=len(plan))
    path = folder/'config.json'
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise RuntimeError('Settings, models, machine or script changed. Choose a fresh --out directory.')
    else:
        if db.execute('select count(*) from results').fetchone()[0]:
            raise RuntimeError('Checkpoint has no config. Restore it before resuming.')
        write_json(path,config)
    write_json(folder/'questions.json',rows)
    write_json(folder/'documents.json',docs)
    write_json(folder/'schedule.json',plan)
    return config


def warm(model, options, folder):
    sample = [dict(role='user',content='Reply with just OK.')]
    for ix in range(2):
        result = chat(model,sample,False,dict(options,seed=119+ix,num_predict=12))
        result.pop('thinking',None)
        info = next((m for m in get('ps')['models'] if m['name']==model),{})
        line(folder/'warmups.jsonl',dict(model=model,time=now(),loaded_bytes=info.get('size'),
             gpu_bytes=info.get('size_vram'),context=info.get('context_length'),**result))
        if not info.get('size') or info.get('size_vram') is None or info.get('context_length') is None:
            raise RuntimeError("Ollama /api/ps did not confirm GPU placement and context. Check the installed version.")
        if info['size_vram'] < .99*info['size']:
            raise RuntimeError(f"{model} is only {pct(info['size_vram'],info['size']):.0f}% on the GPU. "
                               'Its timings would be misleading, so nothing more will run.')
        if info.get('context_length') not in (None, options['num_ctx']):
            raise RuntimeError('Unexpected context length in Ollama /api/ps.')


def reset_and_warm(model,options,folder):
    if any(m['name']==model for m in get('ps')['models']):
        unload(model)
        for _ in range(100):
            if not any(m['name']==model for m in get('ps')['models']):
                break
            time.sleep(.2)
        else:
            raise RuntimeError('Unable to clear local model cache. Check for concurrent Ollama use.')
    warm(model,options,folder)


def evaluate(job,q,docs,options):
    r = chat(job['model'],messages(q,docs),job['think'],dict(options,seed=job['seed']))
    if not job['think'] and r['thinking_present']:
        raise RuntimeError('Thinking detected in direct mode. Check the Ollama template before resuming.')
    else:
        r['mode_leak'] = False
    if q['doc_id'] and not 7600 <= r['input_tokens'] <= 8600:
        raise RuntimeError(f"Long input reported {r['input_tokens']} tokens. Check prompt reuse or truncation.")
    if r['input_tokens']+options['num_predict'] > options['num_ctx']:
        raise RuntimeError('Prompt does not leave enough room for the output.')
    # Flag reuse for review rather than dropping results. Older Ollama versions omit the cached count.
    # A few hundred shared tokens (system message, template) are normal. Much more means document reuse.
    r['inspect_cache'] = bool(q['doc_id'] and ((r['cached_tokens'] or 0) > 500 or r['prefill_s'] < .15))
    grade, detail = score(q,r,job['mode']=='work')
    trace = r.pop('thinking')
    return dict(**job,completed=now(),expected=q['expected'],grade=grade,detail=detail,failure='',**r),trace


def benchmark(folder, phase, sizes, options, db, stop_after=REPEATS, *, config=None, deadline=math.inf, save=None):
    rows, docs = dataset(phase=='work')
    lookup = {q['id']:q for q in rows}
    plan = list(jobs(phase,rows,sizes))
    config = config or prepare(folder,phase,sizes,options,rows,docs,plan,db)
    done = {r[0] for r in db.execute('select uid from results')}
    print(f"{phase}: {len(done)}/{len(plan)} complete. Saving to {folder}",flush=True)
    for rep, size in itertools.product(range(1,stop_after+1),sizes):
        todo = [j for j in plan if j['size']==size and j['repeat']==rep and j['uid'] not in done]
        if not todo:
            continue
        model = tag(size)
        already_loaded = any(m['name']==model for m in get('ps')['models'])
        try:
            # A fresh conversation alone does not clear Ollama's prompt cache.
            # Each document occurs once per block. Reload outside the timed calls.
            for block,chunk in itertools.groupby(todo, key=lambda j:j['block']):
                if time.monotonic()>=deadline:
                    return config
                print(f'Warming {model}, block {block}',flush=True)
                reset_and_warm(model,options,folder)
                for j in chunk:
                    if time.monotonic()>=deadline:
                        return config
                    for attempt in range(3):
                        try:
                            data, trace = evaluate(j,lookup[j['id']],docs,options)
                            break
                        except (RuntimeError,OSError,ValueError,http.client.HTTPException) as exc:
                            line(folder/'errors.jsonl',dict(time=now(),uid=j['uid'],error=str(exc),attempt=attempt+1))
                            if attempt==2:
                                raise RuntimeError("Ollama failed three times. Resume to retry this unscored request.") from exc
                            print(f'  retrying {j["uid"]}: {exc}',flush=True)
                            time.sleep(2**attempt)
                            reset_and_warm(model,options,folder)
                    with db:
                        db.execute('insert into results values (?, ?, ?)', (j['uid'],json.dumps(data),trace))
                    done.add(j['uid'])
                    warning = ' [no thinking text]' if j['think'] and not data['thinking_present'] else ''
                    print(f"{len(done):4}/{len(plan)} {j['uid']} {data['grade']} {data['wall_s']:.2f}s "
                          f"{data['input_tokens']} in / {data['output_tokens']} out{warning}",flush=True)
                    if len(done)%50==0 and len(done)<len(plan):
                        if save:
                            save(folder,db,config)
                        else:
                            export(folder,db,config,quiet=True)
        finally:
            if not already_loaded:
                try:
                    unload(model)
                except (RuntimeError,OSError) as exc:
                    print('Unload warning:',exc)
    return config


def connect(folder):
    db = sqlite3.connect(folder/'checkpoint.sqlite3',timeout=5)
    db.execute('create table if not exists results(uid text primary key, record text not null, trace text)')
    return db


def csv_file(folder, name, rows):
    if not rows:
        return
    p = folder/(name+'.csv')
    tmp = p.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def pct(n,total):
    return round(100*n/total,3)


def stopped_empty(x):
    """The model finished by itself but left no answer. An Ollama bug can trap the answer in the thinking text."""
    return x['grade']=='no_answer' and x['done_reason']=='stop' and not x['cap_hit']


def summarize(rows):
    counts = Counter(x['grade'] for x in rows)
    times = sorted(x['wall_s'] for x in rows)
    n = len(rows)
    return dict(n=n, correct=counts['correct'], wrong=counts['wrong'], invalid=counts['invalid'],
                no_answer=counts['no_answer'], accuracy_pct=pct(counts['correct'],n),
                no_answer_pct=pct(counts['no_answer'],n),cap_hits=sum(x['cap_hit'] for x in rows),
                missing_thinking=sum(x['think'] and not x['thinking_present'] for x in rows),
                median_s=stats.median(times),p95_s=times[math.ceil(.95*n)-1],mean_s=stats.mean(times),
                median_prefill_s=stats.median(x['prefill_s'] for x in rows),
                median_decode_s=stats.median(x['decode_s'] for x in rows),
                mode_leaks=sum(x['mode_leak'] for x in rows),stopped_empty=sum(stopped_empty(x) for x in rows),
                failed_requests=sum(x['detail']=='request_failed' for x in rows),
                code_fences=sum(x['detail']=='code_fence' for x in rows),
                min_input=min(x['input_tokens'] for x in rows),max_input=max(x['input_tokens'] for x in rows),
                median_output=stats.median(x['output_tokens'] for x in rows))


def compare(by_question, groups):
    changes, effects = [], []
    for (size, task, qid), pair in sorted(by_question.items()):
        a,b = pair['off'],pair['on']
        if not a or not b or len(a)!=len(b):
            continue
        def passes(xs):
            return sum(x['grade']=='correct' for x in xs)
        off,on = passes(a),passes(b)
        changes.append(dict(size=size,task=task,id=qid,doc_id=a[0]['doc_id'],attempts_per_mode=len(a),
            off_correct=off,on_correct=on,change=on-off,
            direction='improved' if on>off else ('regressed' if on<off else 'tied'),
            off_median_s=stats.median(x['wall_s'] for x in a),on_median_s=stats.median(x['wall_s'] for x in b)))
    # Paired question bootstrap. Repeat draws remain inside their original question.
    for (size,task,mode), group in groups.items():
        if mode != 'off':
            continue
        pairs = [x for x in changes if x['size']==size and x['task']==task]
        if not pairs:
            continue
        diffs = [100*x['change']/x['attempts_per_mode'] for x in pairs]
        rng = random.Random(44)
        n = len(pairs)
        spread = sorted(sum(rng.choices(diffs,k=n))/n for _ in range(2000)) if n>=25 else []
        effects.append(dict(size=size,task=task,questions=n,accuracy_delta_pp=round(stats.mean(diffs),3),
            low95_pp=round(spread[49],3) if spread else '',high95_pp=round(spread[1949],3) if spread else '',
            latency_ratio=round(stats.median(x['wall_s'] for x in groups[size,task,'on'])/
                                stats.median(x['wall_s'] for x in group),3),
            improved=sum(d>0 for d in diffs),regressed=sum(d<0 for d in diffs),tied=sum(d==0 for d in diffs)))
    return changes,effects


def catch_up(small, big):
    """First time at which `small` has at least as many correct answers as `big`, once both have one."""
    a = sorted(x['wall_s'] for x in small if x['grade']=='correct')
    b = sorted(x['wall_s'] for x in big if x['grade']=='correct')
    if not a or not b:
        return None, None
    count = lambda xs,t: sum(x<=t for x in xs)
    start = max(a[0], b[0])
    times = [t for t in sorted(set(a+b)) if t>=start]
    ahead = [count(a,t)>=count(b,t) for t in times]
    first = next((t for t,ok in zip(times,ahead) if ok), None)
    return first, bool(first is not None and all(ahead[times.index(first):]))


def versus(groups, by_question, base=('9','off')):
    """Every configuration against 9B direct. Resamples questions, keeping modes, sizes and repeats together."""
    out = []
    for (size,task,mode),xs in sorted(groups.items()):
        ref = groups.get((base[0],task,base[1]))
        if not ref or (size,mode)==base:
            continue
        ids = sorted({x['id'] for x in xs})
        rate = lambda rows: 100*sum(x['grade']=='correct' for x in rows)/len(rows)
        diffs = [rate(by_question[size,task,i][mode])-rate(by_question[base[0],task,i][base[1]]) for i in ids]
        rng, n = random.Random(45), len(diffs)
        spread = sorted(sum(rng.choices(diffs,k=n))/n for _ in range(2000)) if n>=25 else []
        first, holds = catch_up(xs, ref)
        ref_median = stats.median(x['wall_s'] for x in ref)
        out.append(dict(size=size,mode=mode,task=task,questions=n,correct=sum(x['grade']=='correct' for x in xs),
            correct_9b_direct=sum(x['grade']=='correct' for x in ref),attempts=len(xs),
            accuracy_delta_pp=round(stats.mean(diffs),3),low95_pp=round(spread[49],3) if spread else '',
            high95_pp=round(spread[1949],3) if spread else '',median_s=round(stats.median(x['wall_s'] for x in xs),3),
            median_s_9b_direct=round(ref_median,3),
            correct_by_9b_median=sum(x['grade']=='correct' and x['wall_s']<=ref_median for x in xs),
            correct_9b_by_9b_median=sum(x['grade']=='correct' and x['wall_s']<=ref_median for x in ref),
            catches_up_s='' if first is None else round(first,3),lead_holds='' if holds is None else holds))
    return out


def lookup_vs_returns(changes):
    """Did thinking help returns more than lookup? Resamples documents, so both questions stay together."""
    out = []
    for size in SIZES:
        by_doc = defaultdict(dict)
        for x in changes:
            if x['size']==size and x['doc_id']:
                by_doc[x['doc_id']][x['task']] = 100*x['change']/x['attempts_per_mode']
        diffs = [d[TASKS[3]]-d[TASKS[2]] for d in by_doc.values() if len(d)==2]
        if not diffs:
            continue
        rng, n = random.Random(46), len(diffs)
        spread = sorted(sum(rng.choices(diffs,k=n))/n for _ in range(2000)) if n>=25 else []
        out.append(dict(size=size,documents=n,extra_gain_on_returns_pp=round(stats.mean(diffs),3),
            low95_pp=round(spread[49],3) if spread else '',high95_pp=round(spread[1949],3) if spread else ''))
    return out


def export(folder,db,config,quiet=False):
    records = [json.loads(r[0]) for r in db.execute('select record from results order by rowid')]
    if not records:
        return
    # Report whole repeats only, so every configuration has the same questions and the same number of tries.
    reps = REPEATS if config['phase'] in ('run','work') else 1
    counts = Counter(x['repeat'] for x in records)
    whole = 0
    while whole < reps and counts[whole+1]==config['planned']//reps:
        whole += 1
    used = [x for x in records if x['repeat']<=whole] if whole else records
    groups, byq = defaultdict(list),defaultdict(lambda:defaultdict(list))
    for x in used:
        groups[x['size'],x['task'],x['mode']].append(x)
        byq[x['size'],x['task'],x['id']][x['mode']].append(x)
    for name in ('results','thinking'):
        tmp = folder/(name+'.jsonl.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            if name=='results':
                for x in records:
                    f.write(json.dumps(x,ensure_ascii=False)+'\n')
            else:
                for uid,t in db.execute("select uid,trace from results where trace != '' order by rowid"):
                    f.write(json.dumps(dict(uid=uid,thinking=t),ensure_ascii=False)+'\n')
        tmp.replace(folder/(name+'.jsonl'))
    summary, deadlines, budgets = [],[],[]
    for (size,task,mode),xs in groups.items():
        key = dict(size=size,task=task,mode=mode)
        summary.append(dict(**key,**summarize(xs)))
        for d in (*DEADLINES,math.inf):
            n = sum(x['grade']=='correct' and x['wall_s']<=d for x in xs)
            deadlines.append(dict(**key,deadline_s='full' if d==math.inf else d,correct=n,
                                  attempts=len(xs),correct_by_deadline_pct=pct(n,len(xs))))
        for b in BUDGETS:
            n = sum(x['grade']=='correct' and x['output_tokens']<=b for x in xs)
            budgets.append(dict(**key,token_ceiling=b,correct=n,attempts=len(xs),correct_within_budget_pct=pct(n,len(xs))))
    csv_file(folder,'summary',summary)
    csv_file(folder,'deadlines',deadlines)
    csv_file(folder,'natural_budgets',budgets)
    csv_file(folder,'attempts',[{k:v for k,v in x.items() if k not in ('answer','expected')} for x in records])
    complete = len(records)==config['planned']
    if whole and config['phase']=='run' and whole==REPEATS:
        # Exactly one correct draw identifies questions sensitive to sampling.
        consistency=[]
        for (size,task,mode),xs in groups.items():
            counts=Counter(x['id'] for x in xs if x['grade']=='correct')
            qids={x['id'] for x in xs}
            hist=Counter(counts[i] for i in qids)
            consistency.append(dict(size=size,task=task,mode=mode,questions=len(qids),
                both_correct=hist[2],one_correct=hist[1],neither_correct=hist[0],
                split_pct=pct(hist[1],len(qids))))
        csv_file(folder,'consistency',consistency)
    if whole:
        changes,effects = compare(byq,groups)
        csv_file(folder,'changes',changes)
        csv_file(folder,'effects',effects)
        against = versus(groups,byq)
        csv_file(folder,'versus_9b_direct',against)
        csv_file(folder,'lookup_vs_returns',lookup_vs_returns(changes))
        dashboard(folder,config,groups,effects,summary,against,(whole,reps))
    if not quiet:
        flags = sum(x.get('inspect_cache',False) for x in records)
        if flags:
            print(f'Inspect {flags} long prompts for possible cache reuse. See cached_tokens in attempts.csv.')
        for field,label in (('mode_leaks','direct replies contained thinking text'),
                            ('failed_requests','requests failed every retry and count as no answer'),
                            ('stopped_empty','replies stopped by themselves with no answer. Read their traces in thinking.jsonl'),
                            ('code_fences','replies wrapped JSON in a code fence and count as invalid')):
            total = sum(x[field] for x in summary)
            if total:
                print(f'WARNING: {total} {label}.')
        print(f"{len(records)}/{config['planned']} saved in {folder}. "+('Complete.' if complete else 'Partial results. Repeat the same command to resume.'))
        missing = sum(x['missing_thinking'] for x in summary)
        if missing:
            print(f'WARNING: {missing} thinking requests had no trace. Inspect results before interpreting.')
        if whole and not complete:
            print(f'The report covers {whole} of {reps} repeats ({len(used)} requests).')
        if complete and config['phase']=='pilot' and os.environ.get('THROUGHPUT_MODAL')!='1':
            print('Next: python3 throughput_003_v3.py gate')
        if whole:
            print('Open',folder/'report.html')


def dashboard(folder, config, groups, effects, summary, against=(), repeats=(1,1)):
    """Offline HTML. Only fixed labels and numeric aggregates appear in markup."""
    sizes = config['sizes']
    tasks = [t for t in TASKS if any(k[1]==t for k in groups)]
    colors = dict(zip(SIZES,('#157664','#a35208','#6941ad','#1f599e')))
    def table(labels,rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in labels)+'</tr></thead><tbody>'+''.join(
            '<tr>'+''.join('<td>'+str(y)+'</td>' for y in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    page = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Throughput 003 | Think Longer or Go Bigger?</title><style>
*{box-sizing:border-box}body{margin:4vw auto;padding:0 5%;max-width:1250px;background:#faf9f5;color:#202d38;font:16px/1.55 system-ui}
h1,h2,h3{line-height:1.15}h1{font:normal clamp(34px,5vw,61px)/1.1 Georgia;margin:10px 0 20px}h2{margin:40px 0 12px;font-size:22px}
small{color:#486057;font:bold 12px monospace;letter-spacing:1px}p{max-width:850px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #d7dcd7;white-space:nowrap;padding:9px 11px;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}th{color:#476159}td span{display:block;border-radius:3px;padding:5px 10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px}section{background:white;padding:14px}
svg{width:100%;font:12px system-ui;overflow:visible}h3{margin:4px 0}text{fill:#475769}b{margin-right:12px}</style>''']
    page.append(f"<small>THROUGHPUT &nbsp; / &nbsp; POST 003 &nbsp; / &nbsp; {config['phase'].upper()}</small><h1>Think Longer or Go Bigger?</h1>")
    page.append(f"<p>Qwen3.5 · Q8_0 · {sum(map(len,groups.values())):,} requests · {config['options']['num_predict']:,} output tokens maximum · presence penalty {config['options']['presence_penalty']}</p>")
    if repeats[0]<repeats[1]:
        page.append(f'<p><strong>Early report: {repeats[0]} of {repeats[1]} repeats.</strong></p>')
    if config['phase']!='run':
        page.append('<p><strong>Separate diagnostic or optional run. Excluded from the main comparison.</strong></p>')
    misses=sum(x['missing_thinking'] for x in summary)
    if misses:
        page.append(f'<p>Warning — {misses} thinking requests had no trace.</p>')
    for key,title in [('accuracy_delta_pp','Change in accuracy · on minus off, percentage points'),('latency_ratio','Median response time · on divided by off')]:
        if not effects:
            break
        cells=[]
        for size in sizes:
            row=[size+'B']
            for task in tasks:
                v=next(x[key] for x in effects if x['task']==task and x['size']==size)
                gain = v if key=='accuracy_delta_pp' else 1-v
                label = f'{v:+.1f}' if key=='accuracy_delta_pp' else f'{v:.2f}×'
                color = '17,134,103' if gain>0 else '205,90,50'
                opacity = min(.42,abs(gain)*(.015 if key=='accuracy_delta_pp' else .17))
                row.append(f'<span style="background:rgba({color},{opacity})">{label}</span>')
            cells.append(row)
        page += ['<h2>'+title+'</h2>', table(['Size']+tasks,cells)]
    page.append('<h2>Correct by deadline</h2><p>Share of all attempts that finished correctly by each deadline. The x-axis shows seconds on a log scale. Solid lines show thinking, dashed lines show direct answers.</p>')
    page.append(''.join(f'<b style="color:{colors[s]}">{s}B</b>' for s in sizes))
    page.append('<div class="grid">')
    max_t = max(30,max(x['wall_s'] for g in groups.values() for x in g))
    def xpos(t):
        return 45+430*math.log(max(t,.01)/.01)/math.log(max_t/.01)
    for task in tasks:
        page.append(f'<section><h3>{task.title()}</h3><svg viewBox="0 0 490 250" role="img" aria-label="{task} accuracy by seconds">')
        for pctval in (0,25,50,75,100):
            y=215-2*pctval
            page.append(f'<path d="M45 {y}H475" stroke="#dfe4df"/><text x="39" text-anchor="end" y="{y+4}">{pctval}%</text>')
        for t in (.01,.1,.5,1,2,5,10,30,60,120,300,600):
            if t<=max_t:
                page.append(f'<text text-anchor="middle" x="{xpos(t):.1f}" y="236">{t}</text>')
        for (size,skill,mode),xs in groups.items():
            if skill!=task:
                continue
            d='M45 215'
            for j,t in enumerate(sorted(x['wall_s'] for x in xs if x['grade']=='correct'),1):
                d+=f'H{xpos(t):.2f}V{215-200*j/len(xs):.2f}'
            dash='6 4' if mode=='off' else 'none'
            weight=3 if size=='9' and mode=='off' else 1.8
            page.append(f'<path fill="none" stroke="{colors[size]}" stroke-width="{weight}" stroke-dasharray="{dash}" d="{d}H475"><title>{size}B {mode}</title></path>')
        page.append('</svg></section>')
    page.append('</div><h2>Highest observed success rate</h2><p>Exact ties share a cell. An asterisk flags another configuration within four percentage points. Small gaps are uncertain.</p>')
    winners=[]
    for t in (*DEADLINES,math.inf):
        row=[f'{t:g} s' if t<math.inf else 'Full run']
        for task in tasks:
            rates=[(pct(sum(x['grade']=='correct' and x['wall_s']<=t for x in xs),len(xs)),size+'B '+mode)
                   for (size,skill,mode),xs in groups.items() if skill==task]
            best=max(v for v,_ in rates)
            labels=', '.join(label for v,label in rates if v==best)
            star='*' if any(0<best-v<=4.001 for v,_ in rates) else ''
            row.append(f'{labels} · {best:.1f}%{star}' if best else 'No successes')
        winners.append(row)
    page.append(table(['Deadline']+tasks,winners))
    if against:
        def span(x):
            return f"{x['low95_pp']:+.0f} to {x['high95_pp']:+.0f}" if x['low95_pp']!='' else 'Full run only'
        def catch(x):
            if x['catches_up_s']=='':
                return 'Never'
            return f"{x['catches_up_s']:.1f}s"+('' if x['lead_holds'] else ', then falls behind')
        page.append('<h2>Against 9B answering directly</h2><p>Accuracy difference in percentage points, with a 95% range from resampling questions. '
                    '“Level or ahead from” is the first moment, once both have a correct answer, when this configuration has at least as many as 9B direct.</p>')
        page.append(table(['Task','Model','Mode','Correct','9B direct','Difference','95% range','Median','9B median','Level or ahead from'],
            [[x['task'],x['size']+'B',x['mode'],f"{x['correct']}/{x['attempts']}",f"{x['correct_9b_direct']}/{x['attempts']}",
              f"{x['accuracy_delta_pp']:+.1f}",span(x),f"{x['median_s']:.2f}s",f"{x['median_s_9b_direct']:.2f}s",catch(x)]
             for x in sorted(against,key=lambda r:(TASKS.index(r['task']),float(r['size']),r['mode']))]))
    page.append('<h2>All configurations</h2>')
    page.append(table(['Task','Model','Mode','Correct','Wrong','Invalid','No answer','Median','p95','Prefill¹','Decode¹'],
        [[x['task'],x['size']+'B',x['mode'],f"{x['correct']}/{x['n']}",x['wrong'],x['invalid'],x['no_answer']]+
         [f'{x[key]:.2f}s' for key in ('median_s','p95_s','median_prefill_s','median_decode_s')]
         for x in sorted(summary,key=lambda r:(r['task'],float(r['size']),r['mode']))]))
    page.append('<p>¹ Median server times. Timings include warm requests only. Repeats of 25 questions still represent 25 distinct questions. See effects.csv, versus_9b_direct.csv and lookup_vs_returns.csv for paired uncertainty estimates on full runs.</p>')
    (folder/'report.html').write_text('\n'.join(page),encoding='utf-8')


def gate(folder, price, budget):
    """Read the pilot and decide whether the main run is worth paying for. Returns True for GO."""
    config = json.loads((folder/'config.json').read_text())
    with contextlib.closing(connect(folder)) as db:
        rows = [json.loads(r[0]) for r in db.execute('select record from results order by rowid')]
    warm_file = folder/'warmups.jsonl'
    warms = [json.loads(x) for x in warm_file.read_text().splitlines()] if warm_file.exists() else []
    marks = Counter()

    def say(level, text):
        marks[level] += 1
        print(f'{level:5} {text}')

    sizes = config['sizes']
    say('PASS' if len(rows)==config['planned'] and list(sizes)==list(SIZES) else 'STOP',
        f"Pilot: {len(rows)} of {config['planned']} requests done, sizes {', '.join(sizes)}")
    if not rows or len(rows)!=config["planned"] or list(sizes)!=list(SIZES):
        print("Pilot incomplete. No full-run forecast.")
        return False
    vram = [(w['model'],w.get('gpu_bytes'),w.get('loaded_bytes')) for w in warms]
    if not vram or any(g is None for _,g,_ in vram):
        say('LOOK','GPU: Ollama did not say how much of the model is on the GPU. Run ollama ps')
    else:
        slow = sorted({m for m,g,n in vram if g < .99*n})
        say('STOP' if slow else 'PASS','GPU: '+(', '.join(slow)+' not fully on the GPU' if slow else
            'every model fully on '+str(config['hardware'].get('gpu') or config['hardware'].get('chip'))))
    think = [x for x in rows if x['think']]
    off = sum(not x['thinking_present'] for x in think)
    leak = sum(x['mode_leak'] for x in rows)
    say('STOP' if off>2 or leak>2 else 'LOOK' if off or leak else 'PASS',
        f'Thinking switch: {off} thinking requests had no thinking, {leak} direct requests had some')
    lost = sum(stopped_empty(x) for x in rows)
    say('STOP' if lost>1 else 'LOOK' if lost else 'PASS',f'Lost answers: {lost} replies ended normally with no answer')
    broke = sum(x['detail']=='request_failed' for x in rows)
    say('STOP' if broke>1 else 'LOOK' if broke else 'PASS',f'Failed requests: {broke}')
    reuse = sum(x['inspect_cache'] for x in rows)
    confirmed=sum((x.get('cached_tokens') or 0)>500 and bool(x['doc_id']) for x in rows)
    say('STOP' if confirmed else 'LOOK' if reuse else 'PASS',
        f'Long prompts: {confirmed} high cached-token counts, {reuse} total flagged. Check fast prefill on GPU separately.')
    for size in sizes:
        for mode in ('off','on'):
            xs = [x for x in rows if x['size']==size and x['mode']==mode and not x['cap_hit']]
            bad = sum(x['grade']=='invalid' for x in xs)
            if xs and bad/len(xs) > .25:
                say('LOOK' if size=='0.8' else 'STOP',f'Format: {bad} of {len(xs)} {size}B {mode} answers broke the JSON rule. '
                    'Read them in results.jsonl')
    print('\nShare of thinking requests with schema-valid answers within each token budget')
    print('Size  '+''.join(f'{b:>8,}' for b in BUDGETS if b<=config['options']['num_predict']))
    for size in sizes:
        xs = [x for x in think if x['size']==size]
        if xs:
            print(f'{size+"B":6}'+''.join(f"{pct(sum(x['grade'] in ('correct','wrong') and x['output_tokens']<=b for x in xs),len(xs)):7.0f}%"
                                     for b in BUDGETS if b<=config['options']['num_predict']))
    print()
    for size in sizes:
        xs = [x for x in think if x['size']==size]
        fin = sum(x['grade'] in ('correct','wrong') for x in xs)
        if xs and fin/len(xs) < .5:
            say('STOP' if size in ('4','9') else 'LOOK',f'Unfinished: only {fin} of {len(xs)} {size}B thinking answers finished')
    for task in TASKS:
        got = [sum(x['grade']=='correct' for x in rows if (x['size'],x['mode'],x['task'])==(s,m,task)) for s in sizes for m in ('off','on')]
        n = sum((x['size'],x['mode'],x['task'])==(sizes[0],'off',task) for x in rows)
        if max(got)==0:
            say('STOP',f'{task.title()}: nobody got one right. The task may be broken')
        elif min(got)==n:
            say('LOOK',f'{task.title()}: everyone got everything right, so it cannot show a difference')
        else:
            say('PASS',f'{task.title()}: scores range from {min(got)} to {max(got)} of {n}')
        big = [x['wall_s'] for x in rows if (x['size'],x['mode'],x['task'])==('9','off',task)]
        small = [x for x in think if x['size']!='9' and x['task']==task]
        if big and small:
            t = stats.median(big)
            won = sum(x['grade']=='correct' and x['wall_s']<=t for x in small)
            print(f'      9B direct takes {t:.1f}s. {won} of {len(small)} smaller thinking answers were right and at least that fast')
    cells = defaultdict(list)
    for x in rows:
        cells[x['size'],x['task'],x['mode']].append(x['wall_s'])
    # Include observed warm-up time. Allow 5% extra for unmeasured overhead.
    warm_s=sum(w['wall_s'] for w in warms)*REPEATS
    calls=25*REPEATS
    hours = 1.05*(warm_s+sum(calls*stats.mean(v) for v in cells.values()))/3600
    cap_s=warm_s
    for (size,task,mode),v in cells.items():
        xs=[x for x in rows if (x['size'],x['task'],x['mode'])==(size,task,mode)]
        speeds=[x['decode_tps'] for x in xs if x['decode_tps']]
        if mode=='off' or not speeds:
            cap_s+=calls*stats.mean(v)
        else:
            cap_s+=calls*(stats.mean(x['wall_s']-x['decode_s'] for x in xs)
                           +config['options']['num_predict']/stats.median(speeds))
    top=1.05*cap_s/3600
    print(f'Full run (1,600 calls): ~{hours:.2f} h, ${hours*price:.2f} at ${price:.3f}/h. One repeat: ~{hours/REPEATS:.2f} h, ${hours*price/REPEATS:.2f}')
    print(f'If every thinking answer hits the limit at observed speeds: ~{top:.1f} h, ${top*price:.2f}. This is a scenario, not a ceiling.')
    print('Forecast excludes storage and model downloads. Budget is advisory only.')
    say('STOP' if hours*price>budget else 'PASS',f'Budget: ${hours*price:.2f} against your ${budget:.2f} limit')
    go = not marks['STOP']
    print('\n'+('GO.' if go and not marks['LOOK'] else 'GO, after you read the LOOK lines.' if go else 'STOP. Do not start the paid run yet.'))
    return go


def check():
    if not __debug__:
        raise RuntimeError('Run without -O so self-tests are enabled.')
    rows,docs = dataset()
    assert Counter(q['task'] for q in rows)==Counter({t:25 for t in TASKS})
    assert len({q['id'] for q in rows})==100 and len(docs)==25
    outcomes = Counter(q['expected']['outcome'] for q in rows if q['task']==TASKS[3])
    assert set(outcomes)==set(OUTCOMES) and max(outcomes.values())<=7
    for q in rows:
        if q['doc_id']:
            assert all(text in docs[q['doc_id']] for text in q['evidence'])
        assert score(q,dict(answer=json.dumps(q['expected']),cap_hit=False))[0]=='correct'
    for answer,cap,grade in [('{"amount":120}',False,'correct'),('{"amount":12}',False,'wrong'),
            ('{"amount":true}',False,'invalid'),('{"amount":1,"amount":120}',False,'invalid'),
            ('{"amount":',True,'no_answer'),('',False,'no_answer'),('bad',False,'invalid')]:
        assert score(rows[0],dict(answer=answer,cap_hit=cap))[0]==grade
    for phase,number in [('pilot',160),('run',1600),('smoke',32)]:
        plan=list(jobs(phase,rows,SIZES))
        assert len(plan)==len({j['uid'] for j in plan})==number
        for _,chunk in itertools.groupby(plan,key=lambda j:(j['size'],j['block'])):
            ids=[x['doc_id'] for x in chunk if x['doc_id']]
            assert len(ids)==len(set(ids))
        seeds=defaultdict(set)
        for j in plan:
            seeds[j['size'],j['id'],j['mode']].add(j['seed'])
        assert all(len(seeds[k])==(REPEATS if phase=='run' else 1) for k in seeds)
        assert all(seeds[s,i,'off']==seeds[s,i,'on'] for s,i,_ in list(seeds))
    policy = next(q for q in rows if q['task']==TASKS[3])
    days = next(q for q in rows if q['task']==TASKS[2])
    for q,answer,grade in [(policy,'{"outcome":"maybe"}','invalid'),(policy,'{"outcome":true}','invalid'),
            (days,json.dumps({'days':days['expected']['days']+1}),'wrong'),(days,'{"days":"12"}','invalid'),
            (days,'```json\n{"days":1}\n```','invalid')]:
        assert score(q,dict(answer=answer,cap_hit=False))[0]==grade
    def ans(sec,ok=True):
        return dict(wall_s=sec,grade='correct' if ok else 'wrong')
    assert catch_up([ans(1),ans(5),ans(9)],[ans(4),ans(4.5),ans(6,False)])==(4,False)
    assert catch_up([ans(5),ans(6)],[ans(2)])==(5,True)
    assert catch_up([ans(5)],[ans(1),ans(2)])==(None,False)
    plan = list(jobs('run',rows,SIZES))
    assert [(k,len(list(g))) for k,g in itertools.groupby(plan,key=lambda j:j['repeat'])]==[(1,800),(2,800)]
    assert OPTIONS['num_ctx']>=8600+OPTIONS['num_predict']
    assert all(n==50 for n in Counter((j['size'],j['mode'],j['task']) for j in plan).values())
    first_mode={}
    for j in plan:
        first_mode.setdefault((j['size'],j['id'],j['repeat']),j['mode'])
    assert all(first_mode[s,q,1]!=first_mode[s,q,2] for s,q,r in first_mode)
    assert len(list(jobs('work',dataset(True)[0],['2'])))==50
    print('Checks passed: 100 questions, 25 document pairs, 160 pilot and 1,600 main requests.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command',choices=['check','smoke','pilot','gate','run','report','work'])
    parser.add_argument('--sizes',nargs='+',choices=SIZES,help='Model sizes in billions. Default all, smoke defaults to 9.')
    parser.add_argument('--out',type=Path,default=Path('throughput_003_v3_results'),help='Results root. Phases have separate subfolders.')
    parser.add_argument('--phase',default='run',choices=['smoke','pilot','run','work'],help='Which report to rebuild.')
    parser.add_argument('--penalty',type=float,choices=[0.0,1.5],default=1.5,help='Presence penalty. 0 uses a separate directory.')
    parser.add_argument('--stop-after',type=int,choices=[1,2],default=REPEATS,help='Stop the main run after this many repeats. Repeat the command with a higher number to continue.')
    parser.add_argument('--price',type=float,default=RATE,help='Estimated hourly compute price, for the gate estimate.')
    parser.add_argument('--budget',type=float,default=8.0,help='The gate says STOP if the full run would cost more.')
    args=parser.parse_args()
    if args.command=='check':
        check()
        return
    phase = args.phase if args.command=='report' else 'pilot' if args.command=='gate' else args.command
    sizes = args.sizes or (['9'] if phase=='smoke' else list(SIZES))
    if len(set(sizes))!=len(sizes):
        parser.error('Duplicate model size.')
    if args.command=='work' and len(sizes)!=1:
        parser.error('Select one size for the optional work-field experiment, e.g. work --sizes 2.')
    folder=args.out.resolve()/(phase+('' if args.penalty else '_penalty0'))
    if args.command in ('report','gate') and not (folder/'checkpoint.sqlite3').exists():
        parser.error('No checkpoint in '+str(folder))
    if args.command=='gate':
        sys.exit(0 if gate(folder,args.price,args.budget) else 1)
    folder.mkdir(parents=True,exist_ok=True)
    with contextlib.closing(connect(folder)) as db:
        if args.command=='report':
            config=json.loads((folder/'config.json').read_text())
            export(folder,db,config)
            return
        # Advisory lock is released by the OS on exit, including interrupted runs.
        lock=(folder/'writer.lock').open('a')
        try:
            if os.name=='posix':
                import fcntl
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError('A writer is already using this phase.')
            try:
                config=benchmark(folder,phase,sizes,dict(OPTIONS,presence_penalty=args.penalty),db,args.stop_after)
            except KeyboardInterrupt:
                print('\nStopped. Completed requests are saved. Use the same command to resume.')
                if (folder/'config.json').exists():
                    export(folder,db,json.loads((folder/'config.json').read_text()))
                raise
            export(folder,db,config)
        finally:
            lock.close()


if __name__=='__main__':
    try:
        main()
        sys.exit(0)
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError,ValueError,OSError,sqlite3.Error) as e:
        sys.exit(f'Error: {e}\nCompleted requests remain in the checkpoint.')


# Modal runtime. Only loopback requests are timed. No public inference endpoint.
import modal
import shutil
import tempfile
import zipfile

app = modal.App("throughput-003")
cache = modal.Volume.from_name("throughput-003-models", create_if_missing=True)
results = modal.Volume.from_name("throughput-003-results", create_if_missing=True)
OUTPUT = Path("/results")
OLLAMA_VERSION = "0.40.25"
ARCHIVE_SHA = "48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99"
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("curl", "zstd", "ca-certificates")
         .run_commands(
             f"curl -fsSL --retry 3 https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/ollama-linux-amd64.tar.zst -o /tmp/ollama.tar.zst"
             f" && echo '{ARCHIVE_SHA}  /tmp/ollama.tar.zst' | sha256sum -c -"
             " && tar --zstd -xf /tmp/ollama.tar.zst -C /usr && rm /tmp/ollama.tar.zst"
             " && test -x /usr/bin/ollama")
         .env({"THROUGHPUT_MODAL":"1","OLLAMA_MODELS":"/models","OLLAMA_HOST":"127.0.0.1:11434",
               "OLLAMA_NUM_PARALLEL":"1","OLLAMA_MAX_LOADED_MODELS":"1",
               "OLLAMA_NO_CLOUD":"1","OLLAMA_CONTEXT_LENGTH":str(OPTIONS["num_ctx"])}))


@contextlib.contextmanager
def server():
    proc = subprocess.Popen(["/usr/bin/ollama","serve"])
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("Ollama failed to start. Check the logs.")
            try:
                version = get("version")["version"]
            except (OSError,RuntimeError):
                time.sleep(.5)
                continue
            if version != OLLAMA_VERSION:
                raise RuntimeError(f"Unexpected version {version}")
            break
        else:
            raise RuntimeError("Timed out starting Ollama.")
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def pull_missing(sizes):
    known = {m["name"] for m in get("tags")["models"]}
    for size in sizes:
        if tag(size) in known:
            continue
        print("Downloading", tag(size),flush=True)
        with request("pull",json.dumps(dict(model=tag(size),stream=True)).encode()) as response:
            final = {}
            for raw in response:
                if raw.strip():
                    final=json.loads(raw)
                    if final.get("error"):
                        raise RuntimeError(final["error"])
            if final.get("status")!="success":
                raise RuntimeError("Model download incomplete")
        cache.commit()
    verify_models(sizes)


def publish(folder, db, config, final=False):
    # SQLite runs on local scratch only. Store a closed, consistent snapshot
    # inside the archive. Replace the previous ZIP only after it is complete.
    if final:
        export(folder,db,config,quiet=True)
    snap=folder/"snapshot.db"
    with contextlib.closing(sqlite3.connect(snap)) as out:
        db.backup(out)
    dest=OUTPUT/(folder.name+".zip")
    temp=dest.with_suffix(".upload")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(folder.iterdir()):
            if p.suffix in (".csv",".json",".jsonl",".html",".txt"):
                z.write(p,p.name)
        z.write(snap,"checkpoint.sqlite3")
    temp.replace(dest)
    results.commit()
    n=db.execute("select count(*) from results").fetchone()[0]
    print(f"Saved {n}/{config['planned']} to {dest.name}",flush=True)


def restore(folder):
    prior=OUTPUT/(folder.name+".zip")
    if prior.exists():
        with zipfile.ZipFile(prior) as z:
            for name in ("checkpoint.sqlite3","config.json","warmups.jsonl","errors.jsonl"):
                if name in z.namelist():
                    with z.open(name) as read, (folder/name).open("wb") as write:
                        shutil.copyfileobj(read,write)



def modal_machine():
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total",
        "--format=csv,noheader"],text=True).strip()
    if not {"A10","A10G"}.intersection(gpu.split(",")[0].split()) or "\n" in gpu:
        raise RuntimeError("Expected one A10, found "+gpu)
    return dict(os=platform.system(), arch=platform.machine(), gpu=gpu,
                python=platform.python_version(), cpu_requested=2, memory_mib=16384)



def cloud_run(folder, phase, sizes, options, deadline, stop_after=REPEATS, price=RATE, budget=8.0):
    rows,docs=dataset()
    plan=list(jobs(phase,rows,sizes))
    restore(folder)
    with contextlib.closing(connect(folder)) as db:
        config=prepare(folder,phase,sizes,options,rows,docs,plan,db)
        try:
            benchmark(folder,phase,sizes,options,db,stop_after,config=config,deadline=deadline,save=publish)
        finally:
            count=db.execute("select count(*) from results").fetchone()[0]
            publish(folder,db,config,final=True)
        if phase=="pilot" and count==len(plan):
            notes=io.StringIO()
            with contextlib.redirect_stdout(notes):
                gate(folder,price,budget)
            print(notes.getvalue(),flush=True)
            (folder/"gate.txt").write_text(notes.getvalue(),encoding="utf-8")
            publish(folder,db,config)
        if count<len(plan):
            print("Paused. Resume with the same command, removing --stop-after 1 if used.")
        return f"{count}/{len(plan)} attempts saved. Download {folder.name}.zip."


@app.function(image=image,gpu="A10",cpu=2,memory=16384,timeout=86400,
              scaledown_window=5,max_containers=1,retries=0,
              volumes={"/models":cache,"/results":results})
def experiment(phase: str="smoke", minutes: int=30, penalty: float=1.5,
               stop_after: int=2, price: float=RATE, budget: float=8.0):
    """Select smoke (9B only), pilot (160 calls) or run (1,600 calls).
    Minutes is a soft per-invocation stop, including downloads. Use one job at a time.
    """
    if phase not in ("smoke","pilot","run") or not 1<=minutes<=1380 or penalty not in (0.,1.5):
        raise ValueError("Use smoke/pilot/run, 1–1380 minutes, penalty 0 or 1.5")
    if stop_after not in (1,2) or not (0<price<math.inf and 0<budget<math.inf):
        raise ValueError("Choose stop-after 1 or 2 and positive hourly price and budget.")
    deadline=time.monotonic()+60*minutes
    sizes=["9"] if phase=="smoke" else list(SIZES)
    name="v3_"+phase+("" if penalty else "_penalty0")
    check()
    results.reload()
    cache.reload()
    print("GPU:",modal_machine()["gpu"],"|",phase,"| soft time limit:",minutes,"minutes",flush=True)
    with tempfile.TemporaryDirectory() as tmp, server():
        pull_missing(sizes)
        folder=Path(tmp)/name
        folder.mkdir()
        return cloud_run(folder,phase,sizes,dict(OPTIONS,presence_penalty=penalty),deadline,stop_after,price,budget)



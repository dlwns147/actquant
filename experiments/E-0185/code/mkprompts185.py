"""E-0185 fresh non-benchmark prompts, batch c = E-0182 mkprompts182.py (same generator family, same exclusions incl. the E-0182 batches a and b by src_row and text) with tag c (seed 1855, ids 185000+). Only change: the SEEDS / IDX0 entries for c and this line. usage: mkprompts185.py OUTDIR c NMATH NSTRUCT
 math  : DeepScaleR-Preview rows, same exclusions as E-0172 mkpool172 (8-gram > 20 % vs MATH train+test, MATH-500, AIME24, every `user` text in the E-0132/E-0155/E-0168/... item files) PLUS every prompt of the
         E-0172 pool (prompts512_172), the E-0169 pool (prompts512), E-0178/E-0179 traces (cal76/c24 items) and earlier E-0182 batches, by src_row AND by text overlap.
 struct: programmatic JSON-answer prompts with request-specific required keys (5 families, key names drawn per request)."""
import json, glob, re, random, hashlib, sys, os
import pyarrow as pa, pyarrow.ipc as ipc
OUT, TAG, NM, NS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); os.makedirs(OUT, exist_ok=True)
SEEDS = {'a': 182, 'b': 1822, 'c': 1855, 'd': 1856}; IDX0 = {'a': 182000, 'b': 183000, 'c': 185000, 'd': 186000}
norm = lambda s: re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', s.lower())).strip()
def grams(s, n=8):
    w = norm(s).split(); return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
def arrow(f):
    try: return ipc.open_stream(open(f, 'rb')).read_all()
    except Exception: return ipc.open_file(open(f, 'rb')).read_all()
bench = []
for f in glob.glob('/SSD/huggingface/datasets/EleutherAI___hendrycks_math/*/0.0.0/*/hendrycks_math-*.arrow') + glob.glob('/SSD/huggingface/datasets/HuggingFaceH4___math-500/default/0.0.0/*/*.arrow') + glob.glob('/SSD/huggingface/datasets/HuggingFaceH4___aime_2024/default/0.0.0/*/*.arrow'):
    t = arrow(f); col = 'problem' if 'problem' in t.column_names else t.column_names[0]; bench += t.column(col).to_pylist()
used_rows = set(); extra = 0
def add_items(f):
    global extra
    try: d = json.load(open(f))
    except Exception: return
    if isinstance(d, dict): d = d.get('items') or list(d.values())
    for x in d if isinstance(d, list) else []:
        if isinstance(x, dict) and isinstance(x.get('user'), str): bench.append(x['user']); extra += 1
        if isinstance(x, dict) and 'src_row' in x: used_rows.add(x['src_row'])
for f in (glob.glob('/SSD/actquant_rloop/E-0132/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0168/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0155/data/*items*.json') + glob.glob('/SSD/actquant_rloop/E-0128/p76/*items*.json')
          + glob.glob('/SSD/actquant_rloop/E-016*/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0172/p1cal/*.json') + glob.glob('/SSD/actquant_rloop/E-0172/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0169/p2/*.json')
          + glob.glob('/SSD/actquant_rloop/E-0178/poc/*.json') + glob.glob('/SSD/actquant_rloop/E-0182/truth/prompts_*/math.json')):
    add_items(f)
# E-0178 / E-0179 trace prompts (cal76 / c24 traces): texts are in E-0155/data/c24_items.json and E-0132/items/cal76.json (globbed above)
G = set(); N = set()
for b in bench: G |= grams(b); N.add(norm(b))
d = json.load(open('/SSD/huggingface/datasets/agentica-org___DeepScaleR-Preview-Dataset/deepscaler.json'))
keep = []; drop = dict(overlap=0, exact=0, long=0, short=0, used=0)
for i, x in enumerate(d):
    p = x['problem']; g = grams(p)
    if i in used_rows: drop['used'] += 1; continue
    if norm(p) in N: drop['exact'] += 1; continue
    if g and len(g & G) / len(g) > 0.2: drop['overlap'] += 1; continue
    if len(p) > 3000: drop['long'] += 1; continue
    if len(p) < 20: drop['short'] += 1; continue
    keep.append(i)
random.Random(SEEDS[TAG]).shuffle(keep); pick = keep[:NM]
math_items = [dict(id=f'ds182{TAG}|{i}', idx=IDX0[TAG] + k, user=d[i]['problem'], src_row=i, kind='math') for k, i in enumerate(pick)]
# ---------------- structured-output prompts ----------------
rng = random.Random(SEEDS[TAG] + 7)
NAMES = dict(total=['total_cost_usd', 'amount_due', 'grand_total', 'bill_total', 'final_price'], count=['items_counted', 'units_bought', 'num_items', 'quantity'], flag=['discount_applied', 'is_eligible', 'qualifies', 'over_budget'],
             val=['result_value', 'answer_number', 'computed_value', 'final_number'], big=['largest_term', 'max_value', 'upper_bound_found'], gcd=['gcd_value', 'greatest_common_divisor', 'common_factor'], lcm=['lcm_value', 'least_common_multiple', 'sync_period'],
             who=['winner', 'oldest_person', 'person_first', 'answer_name'], mins=['minutes_elapsed', 'duration_minutes', 'total_minutes'], hour=['arrival_hour_24h', 'end_hour', 'finish_time_hour'], why=['reasoning_summary', 'justification', 'short_explanation'])
def pick_names(*ks):
    out = []
    for k in ks:
        c = rng.choice(NAMES[k])
        while c in out: c = rng.choice(NAMES[k])
        out.append(c)
    return out
def fam_shop():
    n, p, d = rng.randint(7, 40), rng.choice([3, 4, 6, 7, 9, 12, 15]), rng.choice([5, 10, 15, 20]); thr = rng.randint(100, 250); item = rng.choice(['notebooks', 'candles', 'mugs', 'plants', 'batteries'])
    raw = n * p; disc = raw >= thr; tot = raw * (100 - d) / 100 if disc else raw
    k = pick_names('total', 'count', 'flag'); q = f'A shop sells {item} at ${p} each. Maya buys {n} of them. If the pre-discount subtotal is at least ${thr}, a {d}% discount is applied to the whole subtotal. How much does she pay?'
    return q, k, {k[0]: tot, k[1]: n, k[2]: disc}, ['amount she pays in dollars', 'number of items bought', 'true if the discount was applied']
def fam_seq():
    a, dd, n = rng.randint(2, 20), rng.randint(2, 9), rng.randint(12, 40); s = n * (2 * a + (n - 1) * dd) // 2; k = pick_names('val', 'big', 'count')
    return f'An arithmetic sequence starts at {a} and has common difference {dd}. Consider its first {n} terms. Find the sum of those terms and the largest of them.', k, {k[0]: s, k[1]: a + (n - 1) * dd, k[2]: n}, ['sum of the terms', 'largest term', 'number of terms']
def fam_gcd():
    import math
    g = rng.choice([6, 12, 14, 18, 21, 24]); x, y = g * rng.randint(3, 17), g * rng.randint(4, 19); k = pick_names('gcd', 'lcm', 'val')
    return f'Two gears have {x} and {y} teeth. Find the greatest common divisor and the least common multiple of the two tooth counts, and also the number of full turns the smaller gear makes before the two gears are in their starting alignment again.', k, {k[0]: math.gcd(x, y), k[1]: x * y // math.gcd(x, y), k[2]: (x * y // math.gcd(x, y)) // min(x, y)}, ['greatest common divisor', 'least common multiple', 'full turns of the smaller gear']
def fam_time():
    h, m, dh, dm = rng.randint(5, 14), rng.choice([5, 10, 20, 35, 40, 50]), rng.randint(2, 7), rng.choice([15, 25, 45, 55]); tot = dh * 60 + dm; end = (h * 60 + m + tot)
    k = pick_names('mins', 'hour', 'flag')
    return f'A train leaves at {h:02d}:{m:02d} (24-hour clock, same day) and travels for {dh} hours and {dm} minutes. Report the trip length in minutes, the hour (0-23) in which it arrives, and whether it arrives after midnight.', k, {k[0]: tot, k[1]: (end // 60) % 24, k[2]: end >= 1440}, ['trip length in minutes', 'arrival hour 0-23', 'true if arrival is after midnight']
def fam_logic():
    ages = rng.sample(range(21, 70), 3); nm = rng.sample(['Ana', 'Boris', 'Chen', 'Dara', 'Eli', 'Farah'], 3); o = sorted(zip(ages, nm))
    k = pick_names('who', 'val', 'why')
    return f'{nm[0]} is {abs(ages[0]-ages[1])} years {"older" if ages[0]>ages[1] else "younger"} than {nm[1]}. {nm[1]} is {abs(ages[1]-ages[2])} years {"older" if ages[1]>ages[2] else "younger"} than {nm[2]}. {nm[2]} is {ages[2]} years old. Who is the oldest, and what is the sum of the three ages?', k, {k[0]: o[-1][1], k[1]: sum(ages), k[2]: None}, ['name of the oldest person', 'sum of the three ages', 'one sentence of justification']
FAM = [fam_shop, fam_seq, fam_gcd, fam_time, fam_logic]; st = []
for i in range(NS):
    f = FAM[i % len(FAM)]; q, keys, gold, desc = f()
    assert len(set(keys)) == len(keys); spec = '; '.join(f'"{k}" ({dd_})' for k, dd_ in zip(keys, desc))
    user = (q + f'\n\nThink the problem through step by step. Then give your final answer as a single JSON object containing exactly these keys: {spec}. '
            'Use numbers for numeric answers, true/false for yes/no answers and a string for names or text. Put the JSON object last, in a ```json code block.')
    st.append(dict(id=f'st182{TAG}|{i}', idx=IDX0[TAG] + 500 + i, user=user, required_keys=keys, gold={k: gold[k] for k in keys}, family=f.__name__, kind='struct'))
json.dump(math_items, open(f'{OUT}/math.json', 'w')); json.dump(st, open(f'{OUT}/struct.json', 'w'))
aud = dict(tag=TAG, n_math=len(math_items), n_struct=len(st), deepscaler_rows=len(d), kept_after_filters=len(keep), dropped=drop, n_bench_texts=len(bench), used_rows_excluded=len(used_rows), item_texts_added=extra,
           math_sha256=hashlib.sha256(open(f'{OUT}/math.json', 'rb').read()).hexdigest(), struct_sha256=hashlib.sha256(open(f'{OUT}/struct.json', 'rb').read()).hexdigest(), src_rows=pick)
json.dump(aud, open(f'{OUT}/audit.json', 'w'), indent=1); print({k: v for k, v in aud.items() if k != 'src_rows'})

"""E-0186 fresh prompts, batch e: the programmatic structured-output (JSON-answer) arithmetic word-problem families of E-0185 mkprompts185.py
(= E-0182 generator family), copied verbatim with tag e (seed 1857, ids 187500+). Deviation: the DeepScaleR math pool of that generator lives
only on gs15 (/SSD/huggingface/datasets; gs15 is not to be used), so batch e uses the generator's programmatic half only. Exclusion: no
text equal to any prompt of E-0185 batches c and d. usage: mkprompts186.py OUTDIR N"""
import json, random, hashlib, sys, os
OUT, NS = sys.argv[1], int(sys.argv[2]); os.makedirs(OUT, exist_ok=True)
TAG = 'e'; SEEDS = {'e': 1857}; IDX0 = {'e': 187000}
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
old = set()
for f in ('../../E-0185/results/prompts_c/struct.json', '../../E-0185/results/prompts_d/struct.json', '../../E-0185/results/prompts_c/math.json'):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
    if os.path.exists(p): old |= {x['user'] for x in json.load(open(p))}
clash = sum(x['user'] in old for x in st); assert clash == 0, clash
assert len({x['user'] for x in st}) == len(st)
json.dump(st, open(f'{OUT}/prompts.json', 'w'))
aud = dict(tag=TAG, seed=SEEDS[TAG], n=len(st), excluded_texts=len(old), clash=clash, sha256=hashlib.sha256(open(f'{OUT}/prompts.json', 'rb').read()).hexdigest(),
           families={f.__name__: sum(x['family'] == f.__name__ for x in st) for f in FAM})
json.dump(aud, open(f'{OUT}/audit.json', 'w'), indent=1); print(aud)

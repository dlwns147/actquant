"""E-0113 smoke (b) summary: per arm and item: tokens, cap hit, B_b, expected scoring rounds, boxed answer vs gold (exact string after strip),
first token divergence vs the evict-nothing reference of the same b (must be >= the first scoring step: decode index B_b + 128), and the run's
STATS (scoring rounds, compaction checks, max c - P <= B_b + 128).  usage: python sum113.py <smokeB dir> > summary.json"""
import glob, json, os, sys
D = sys.argv[1]
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; d = 1; o = j
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[o:j - 1] if d == 0 else None
def load(f): return {(r['id'], r['k']): r for r in map(json.loads, open(f))}
refs = {os.path.basename(f): load(f) for f in glob.glob(f'{D}/EV*_inf*.jsonl')}
out = {}
for f in sorted(glob.glob(f'{D}/EV*.jsonl')):
    arm = os.path.basename(f)[:-6]
    if '_inf' in arm: continue
    b = arm[2:].split('snap')[0].split('rkv')[0]
    ref = next((v for k, v in refs.items() if k.startswith(f'EV{b}snap_inf') and (('stress' in arm) == ('ref4k' in k))), None)
    tim = [json.loads(l) for l in open(f'{D}/timing_{arm}.jsonl')] if os.path.exists(f'{D}/timing_{arm}.jsonl') else []
    rows = []
    for key, r in load(f).items():
        x = dict(id=r['id'], n_in=r['n_in'], n_tokens=r['n_tokens'], hit_cap=r['hit_cap'], B_b=r['B_b'], rounds_expected=r['n_evict_rounds_expected'],
                 first_eviction_at=(r['B_b'] + 128 if r['B_b'] else None), answer=boxed(r['text']), gold=r['gold'], correct=(boxed(r['text']) or '').strip() == str(r['gold']).strip(),
                 preempted=r['preempted'], tail=r['text'][-160:])
        if ref and key in ref:
            a, g = ref[key]['gen_ids'], r['gen_ids']
            x['first_div_vs_noevict'] = next((i for i, (u, v) in enumerate(zip(a, g)) if u != v), None if a == g else min(len(a), len(g)))
            x['prefix_ok'] = x['first_div_vs_noevict'] is None or x['first_eviction_at'] is None or x['first_div_vs_noevict'] >= x['first_eviction_at']
        rows.append(x)
    out[arm] = dict(rows=rows, stats=tim[-1]['stats'] if tim else None, tok_s=tim[-1]['tok_s'] if tim else None)
print(json.dumps(out, indent=1))

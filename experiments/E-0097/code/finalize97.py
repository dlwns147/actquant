"""E-0097 locked analyzer: python finalize97.py <dest> [--smoke N]. CPU only, runs in aqrl_main on gs15 (env.sh).
Every row scored with E-0087 finalize87.score (cap 32,768, capped = 0). Writes per_unit.jsonl, outputs.jsonl, metrics.json,
verdict_record.json, tables.md, inventory.json; finalize.done when every arm has its 400 units (full run only). Exit 4 if short."""
import argparse, collections, hashlib, json, os, sys
import numpy as np
E = '/SSD/actquant_rloop/work/rloop/experiments'; sys.path.insert(0, f'{E}/E-0087/code')
from finalize87 import score
from hybridquant.eval import repeat_ratio
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('dest'); ap.add_argument('--smoke', type=int, default=0); a = ap.parse_args(); os.makedirs(a.dest, exist_ok=True)
CAP = 32768; R7 = '/SSD/actquant_rloop/E-0097/raw'; R6 = '/SSD/actquant_rloop/E-0096/raw'
tc = lambda k: dict(e90=[f'{R7}/Tc_{k}_e90.jsonl'], new200=[f'{R7}/Tc_{k}_new200.jsonl'])
SRC = {'T/fp': dict(e90=[f'{R6}/fp.jsonl'], new200=[f'{R7}/fp.jsonl']),
       'T/uniform': dict(e90=[f'{R7}/kv2_e90s0.jsonl', f'{R7}/kv2_e90s1.jsonl'], new200=[f'{R7}/kv2_new200.jsonl']),
       'T/knap': tc('2_knap_short_kl'), 'T/grid': tc('3_grid_short_kl'), 'T/knap_long': tc('4_knap_long'), 'T/progressive': tc('6_progressive')}
ITEMS = dict(e90=json.load(open(f'{E}/E-0090/results/items/items.json')), new200=json.load(open(f'{E}/E-0097/results/items/new200.json')))
part_of, meta = {}, {}
for p, its in ITEMS.items():
    assert len(its) == 200
    for x in its:
        assert x['id'] not in part_of, ('item in two parts / twice', x['id']); part_of[x['id']] = p; meta[x['id']] = x
keep = {x['id'] for its in ITEMS.values() for x in its[:a.smoke or None]}
tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
BINS = ['<4K', '4-8K', '8-16K', '16-32K', 'cap']
bn = lambda n: 'cap' if n >= CAP else BINS[int(np.searchsorted([4096, 8192, 16384], n, side='right'))]
C, inv, prompt = {}, {}, {}
for g, parts in SRC.items():
    C[g] = {}
    for p, fns in parts.items():
        info = collections.Counter(); seen = set()
        for fn in fns:
            for line in open(fn):
                x = json.loads(line); i = x['id']; info['rows'] += 1
                if i not in part_of or part_of[i] != p: info['foreign'] += 1; continue
                if i in seen: info['duplicate'] += 1; continue
                seen.add(i)
                if i not in keep: continue
                if x['gold'] != meta[i]['gold'] or x['idx'] != meta[i]['idx']: info['gold_or_idx_mismatch'] += 1
                if x['cap'] != CAP: info['wrong_cap'] += 1
                if not (x['n_tokens'] == len(x['gen_ids']) == len(x['margins']) == len(x['lps']) == len(x['ents'])) or not x['gen_ids']: info['bad_signals'] += 1
                if prompt.setdefault(i, x['prompt_len']) != x['prompt_len']: info['prompt_len_differs_between_arms'] += 1
                r = score(x, CAP, tok); m = np.array(x['margins']); e = np.array(x['ents']); l = np.array(x['lps'])
                C[g][i] = dict(id=i, group=g, part=p, level=x['level'], gold=x['gold'], answer=r['answer'], acc=int(r['correct']), ftype=r['ftype'], cap_hit=int(r['hit_cap']),
                    closed=int(bool(r['think_closed'])), n_tokens=x['n_tokens'], prompt_len=x['prompt_len'], rep=float(repeat_ratio(x['gen_ids'])), margin_median=float(np.median(m)),
                    low_margin=float((m < .5).mean()), ent_mean=float(e.mean()), lp_mean=float(l.mean()), tail_margin_median=float(np.median(m[-1000:])), tail_ent_mean=float(e[-1000:].mean()),
                    engine=x['engine'], B=x['B'], text_head=x['text'][:300], text_tail=x['text'][-800:], raw=fn)
        info['missing'] = len({q['id'] for q in ITEMS[p]} - seen); inv[f'{g}/{p}'] = dict(info)
short = {g: len(d) for g, d in C.items() if len(d) != len(keep)}
bad = {k: v for k, v in inv.items() if any(v.get(f, 0) for f in ('foreign', 'duplicate', 'gold_or_idx_mismatch', 'wrong_cap', 'bad_signals', 'prompt_len_differs_between_arms'))}
fpbin = {i: bn(z['n_tokens']) for i, z in C['T/fp'].items()}
with open(f'{a.dest}/per_unit.jsonl', 'w') as pu, open(f'{a.dest}/outputs.jsonl', 'w') as ou:
    for g, d in C.items():
        for i, z in d.items():
            by = dict(level=z['level'], part=z['part'], length_bin=bn(z['n_tokens']), finished='capped' if z['cap_hit'] else 'finished', failure=z['ftype'], fp_length_bin=fpbin.get(i, 'na'))
            for mt, k in (('acc', 'acc'), ('cap', 'cap_hit'), ('tokens', 'n_tokens')): pu.write(json.dumps(dict(metric=mt, group=g, unit=i, value=z[k], by=by)) + '\n')
            ou.write(json.dumps(z) + '\n')

def paired(g, h, ids=None, boot=10000):
    """g - h on accuracy over common items: paired bootstrap, 95% and Bonferroni-3 (alpha .05/3) intervals."""
    k = sorted(set(C[g]) & set(C[h]) if ids is None else ids)
    if not k: return None
    d = np.array([C[g][i]['acc'] - C[h][i]['acc'] for i in k], float); bs = d[np.random.default_rng(0).integers(0, len(d), (boot, len(d)))].mean(1)
    q = lambda v: float(np.quantile(bs, v))
    return dict(n=len(k), diff=float(d.mean()), lo95=q(.025), hi95=q(.975), lo_bonf=q(.05 / 6), hi_bonf=q(1 - .05 / 6), a_only=int((d > 0).sum()), b_only=int((d < 0).sum()),
                both=sum(C[g][i]['acc'] and C[h][i]['acc'] for i in k), neither=sum(not C[g][i]['acc'] and not C[h][i]['acc'] for i in k))

def decide(primary, rivals):
    replace = primary['diff'] >= .05 - 1e-12 and primary['lo95'] > 0 and all(v['lo_bonf'] > -.03 for v in rivals.values())
    loss = primary['hi95'] < .05 - 1e-12
    return 'REPLACE' if replace else 'LOSS' if loss else 'UNRESOLVED'
# known answers of the rule (synthetic intervals)
_p = lambda d, l, h: dict(diff=d, lo95=l, hi95=h)
assert decide(_p(.06, .01, .11), {'r': dict(lo_bonf=-.02)}) == 'REPLACE' and decide(_p(.06, .01, .11), {'r': dict(lo_bonf=-.04)}) == 'UNRESOLVED'
assert decide(_p(0., -.04, .04), {}) == 'LOSS' and decide(_p(.02, -.02, .06), {}) == 'UNRESOLVED'

RIV = ['T/uniform', 'T/grid', 'T/progressive']
prim = paired('T/knap_long', 'T/knap'); riv = {g: paired('T/knap_long', g) for g in RIV}
def trans(g, h):
    c = collections.Counter()
    for i in sorted(set(C[g]) & set(C[h])):
        s = lambda z: 'capped' if z['cap_hit'] else 'correct' if z['acc'] else 'finished_wrong'
        c[f'{s(C[h][i])}->{s(C[g][i])}'] += 1
    return dict(c)
rec = dict(rule='REPLACE = (knap_long - knap) >= .05 and lo95 > 0 and Bonferroni-3 lo(knap_long - rival) > -.03 for uniform, grid, progressive; LOSS = hi95(knap_long - knap) < .05; else UNRESOLVED',
           label=decide(prim, riv), primary=prim, rivals=riv, non_inferior={g: bool(v['lo_bonf'] > -.03) for g, v in riv.items()},
           mechanism_C_knap_to_knap_long=trans('T/knap_long', 'T/knap'), smoke_units_per_part=a.smoke, analyzer_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
json.dump(rec, open(f'{a.dest}/verdict_record.json', 'w'), indent=1)
mean = lambda v: float(np.mean(v)) if len(v) else float('nan')
def summ(Z):
    return dict(n=len(Z), acc=mean([z['acc'] for z in Z]), cap=mean([z['cap_hit'] for z in Z]), closed=mean([z['closed'] for z in Z]), tokens_mean=mean([z['n_tokens'] for z in Z]),
                tokens_median=float(np.median([z['n_tokens'] for z in Z])) if Z else None, ftype=dict(collections.Counter(z['ftype'] for z in Z)), rep_mean_capped=mean([z['rep'] for z in Z if z['cap_hit']]),
                rep_mean_finished=mean([z['rep'] for z in Z if not z['cap_hit']]), margin_median=mean([z['margin_median'] for z in Z]), low_margin=mean([z['low_margin'] for z in Z]),
                ent=mean([z['ent_mean'] for z in Z]), lp=mean([z['lp_mean'] for z in Z]), tail_margin=mean([z['tail_margin_median'] for z in Z]), tail_ent=mean([z['tail_ent_mean'] for z in Z]))
json.dump(dict(arms={g: summ(list(d.values())) for g, d in C.items()}, by_part={g: {p: summ([z for z in d.values() if z['part'] == p]) for p in ITEMS} for g, d in C.items()},
               by_level={g: {str(l): summ([z for z in d.values() if z['level'] == l]) for l in sorted({z['level'] for z in d.values()}, key=str)} for g, d in C.items()}),
          open(f'{a.dest}/metrics.json', 'w'), indent=1)
json.dump(dict(rows=inv, short=short, problems=bad, B={g: sorted({z['B'] for z in d.values()}) for g, d in C.items()}, engines={g: sorted({z['engine'] for z in d.values()}) for g, d in C.items()}),
          open(f'{a.dest}/inventory.json', 'w'), indent=1)
# tables
pc = lambda v: '-' if v != v else f'{100 * v:.1f}'
fmt = lambda p: '-' if p is None else f"{100*p['diff']:+.1f} [{100*p['lo95']:+.1f}, {100*p['hi95']:+.1f}] ({p['a_only']}/{p['b_only']}, n {p['n']})"
G = list(C); L = ['## Arms (cap 32,768; capped = 0)', '', '| arm | n | acc | e90 | new200 | cap % | closed % | tokens mean / median | failure types | rep capped / finished | margin med | low-margin % | entropy | lp | tail1k margin / entropy |', '|' + '---|' * 15]
for g, d in C.items():
    s = summ(list(d.values())); pp = {p: mean([z['acc'] for z in d.values() if z['part'] == p]) for p in ITEMS}
    L.append(f"| {g} | {s['n']} | {pc(s['acc'])} | {pc(pp['e90'])} | {pc(pp['new200'])} | {pc(s['cap'])} | {pc(s['closed'])} | {s['tokens_mean']:.0f} / {s['tokens_median']:.0f} | {s['ftype']} | {s['rep_mean_capped']:.3f} / {s['rep_mean_finished']:.3f} | {s['margin_median']:.2f} | {pc(s['low_margin'])} | {s['ent']:.3f} | {s['lp']:.3f} | {s['tail_margin']:.2f} / {s['tail_ent']:.3f} |")
L += ['', '## Paired accuracy differences, points [95%] (row-only / other-only)', '', '| contrast | diff | Bonferroni-3 interval |', '|---|---|---|']
for g, h in [('T/knap_long', 'T/knap'), ('T/knap_long', 'T/uniform'), ('T/knap_long', 'T/grid'), ('T/knap_long', 'T/progressive'), ('T/knap_long', 'T/fp'), ('T/knap', 'T/uniform'), ('T/grid', 'T/knap'), ('T/progressive', 'T/knap'), ('T/fp', 'T/knap'), ('T/fp', 'T/uniform'), ('T/fp', 'T/progressive'), ('T/fp', 'T/grid')]:
    p = paired(g, h); L.append(f"| {g} - {h} | {fmt(p)} | [{100*p['lo_bonf']:+.1f}, {100*p['hi_bonf']:+.1f}] |")
base = list(C['T/knap'])
def strat(name, key, levels):
    L.extend(['', f'## By {name}: acc / cap % per arm (n); paired knap_long minus', '', '| level | ' + ' | '.join(G) + ' | - knap | - uniform | - grid | - progressive | - fp |', '|' + '---|' * (len(G) + 6)])
    for lv in levels:
        ids = [i for i in base if key(i) == lv]
        if not ids: continue
        L.append(f'| {lv} (n {len(ids)}) | ' + ' | '.join(f"{pc(mean([C[g][i]['acc'] for i in ids if i in C[g]]))} / {pc(mean([C[g][i]['cap_hit'] for i in ids if i in C[g]]))}" for g in G) + ' | ' + ' | '.join(fmt(paired('T/knap_long', h, ids)) for h in ['T/knap', 'T/uniform', 'T/grid', 'T/progressive', 'T/fp']) + ' |')
strat('level', lambda i: C['T/knap'][i]['level'], sorted({z['level'] for z in C['T/knap'].values()}, key=str))
strat('part', lambda i: part_of[i], list(ITEMS))
strat('fp output length (item-level)', lambda i: fpbin[i], BINS)
strat('knap output length (conditioned on the comparator; selection effect)', lambda i: bn(C['T/knap'][i]['n_tokens']), BINS)
L += ['', "## By each arm's own output length: n / acc", '', '| bin | ' + ' | '.join(G) + ' |', '|' + '---|' * (len(G) + 1)]
for b in BINS:
    L.append(f'| {b} | ' + ' | '.join((lambda Z: f"{len(Z)} / {pc(mean([z['acc'] for z in Z]))}")([z for z in C[g].values() if bn(z['n_tokens']) == b]) for g in G) + ' |')
L += ['', "## Finished vs capped (each arm's own): n / acc", '', '| | ' + ' | '.join(G) + ' |', '|' + '---|' * (len(G) + 1)]
for nm, v in (('finished', 0), ('capped', 1)):
    L.append(f'| {nm} | ' + ' | '.join((lambda Z: f"{len(Z)} / {pc(mean([z['acc'] for z in Z]))}")([z for z in C[g].values() if z['cap_hit'] == v]) for g in G) + ' |')
L += ['', '## Transitions other-arm state -> knap_long state (capped / correct / finished_wrong)', '', '| vs | transitions |', '|---|---|']
for h in ['T/knap', 'T/uniform', 'T/grid', 'T/progressive', 'T/fp']: L.append(f'| {h} | {dict(sorted(trans("T/knap_long", h).items()))} |')
open(f'{a.dest}/tables.md', 'w').write('\n'.join(L) + '\n')
print(json.dumps(rec['primary']), rec['label'], 'short', short, 'problems', bad)
if short or bad: sys.exit(4)
if not a.smoke:
    ids = ['E-0096-L5', 'E-0097-new200-fp', 'E-0097-kv2-s0', 'E-0097-kv2-s1', 'E-0097-Tc-2-e90', 'E-0097-Tc-2-new200', 'E-0097-Tc-3-e90', 'E-0097-Tc-3-new200', 'E-0097-Tc-4_knap_long', 'E-0097-Tc-6_progressive']
    json.dump(dict(run_ids=ids, raw={g: v for g, v in SRC.items()}, units_per_arm=len(keep)), open(f'{a.dest}/finalize.done', 'w'), indent=1)

"""E-0100 (revision 3) locked analyzer: python finalize100.py <dest> [--smoke] [--raw DIR] [--bytes bytes100.json]. CPU only; runs in the tf5 container (env of E-0098).
Arms R / K / S / Sb, raw rows <raw>/<arm>_<e90|new200>.jsonl (run100.py output). Every row scored with E-0087 finalize87.score (cap = the row's cap, capped = 0).
Bins = the item's fp output length (E-0097 outputs.jsonl, group T/fp): <4K, 4-8K, 8-16K, 16-32K, cap (fp hit 32,768).
cost_X(b) = 100 * (acc_R - acc_X) over the bin's items (points lost); MB_S / MB_Sb = measured state bytes freed per sequence (bytes100.json); MB_K(b) = 2,048 B x mean total length
(prompt + fp output) of the bin's items. d(b) = cost_S / MB_S - cost_K / MB_K(b) (points per MB), per-unit form u_i = 100 [(R_i - S_i) / MB_S - (R_i - K_i) / MB_K(b)], so the bin mean of u is d(b).
Test: per bin paired bootstrap (10k, items resampled jointly across arms), two-sided p, Holm over the bins, Holm-level interval (alpha / m), MDD = (z_{1-alpha/2m} + z_.8) * SE (80% power).
A bin side counts as RESOLVED only if its Holm p < .05 AND |d| >= MDD (review_3 / PI 12-12 04:5x: INCONCLUSIVE where the detectable d exceeds the observed one).
FLIP = d < 0 resolved in the shortest bin AND d > 0 resolved in the longest bin (16-32K; the 'cap' bin is reported, not a registered end); KV-ALWAYS = d > 0 resolved in every length bin; else INCONCLUSIVE.
Writes per_unit.jsonl, outputs.jsonl, metrics.json, verdict_record.json, tables.md, inventory.json; finalize.done when all 4 arms have 400 units (full run only). Exit 4 if short."""
import argparse, collections, hashlib, json, math, os, sys
import numpy as np
from statistics import NormalDist
E = '/SSD/actquant_rloop/work/rloop/experiments'; sys.path.insert(0, f'{E}/E-0087/code')
ap = argparse.ArgumentParser(); ap.add_argument('dest'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--raw', default='/SSD/actquant_rloop/E-0100/raw')
ap.add_argument('--bytes', default=f'{E}/E-0100/results/bytes100.json'); ap.add_argument('--items', default=''); ap.add_argument('--boot', type=int, default=10000); a = ap.parse_args()
os.makedirs(a.dest, exist_ok=True)
from finalize87 import score
from hybridquant.eval import repeat_ratio
from transformers import AutoTokenizer
ARMS = ['R', 'K', 'S', 'Sb']; BINS = ['<4K', '4-8K', '8-16K', '16-32K', 'cap']; LEN_BINS = BINS[:4]; KV_B_PER_TOKEN = 2048
ITEMS = dict(e90=json.load(open(f'{E}/E-0090/results/items/items.json')), new200=json.load(open(f'{E}/E-0097/results/items/new200.json')))
part_of, meta = {}, {}
for p, its in ITEMS.items():
    assert len(its) == 200
    for x in its: assert x['id'] not in part_of; part_of[x['id']] = p; meta[x['id']] = x
keep = {x['id'] for its in ITEMS.values() for x in its}
if a.items: keep = set(json.load(open(a.items)))             # smoke: the ids of the smoke items
FP = {}
for l in open(f'{E}/E-0097/results/outputs.jsonl'):
    z = json.loads(l)
    if z['group'] == 'T/fp': FP[z['id']] = z
assert len(FP) == 400
bin_of = lambda n: 'cap' if n >= 32768 else BINS[int(np.searchsorted([4096, 8192, 16384], n, side='right'))]
fpbin = {i: bin_of(z['n_tokens']) for i, z in FP.items()}; fptot = {i: z['prompt_len'] + z['n_tokens'] for i, z in FP.items()}
B = json.load(open(a.bytes)); MB_S = B['freed_bytes_S'] / 1e6; MB_SB = B['freed_bytes_Sb'] / 1e6
tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
suffix = '_smoke' if a.smoke else ''
C, inv = {g: {} for g in ARMS}, {}
for g in ARMS:
    for p in ITEMS:
        fn = f'{a.raw}/{g}_{p}{suffix}.jsonl'; info = collections.Counter(); seen = set()
        for line in (open(fn) if os.path.exists(fn) else []):
            x = json.loads(line); i = x['id']; info['rows'] += 1
            if i not in part_of or part_of[i] != p: info['foreign'] += 1; continue
            if i in seen: info['duplicate'] += 1; continue
            seen.add(i)
            if i not in keep: continue
            cap = 32768 if not a.smoke else x['cap']
            if x['gold'] != meta[i]['gold'] or x['idx'] != meta[i]['idx']: info['gold_or_idx_mismatch'] += 1
            if x['cap'] != cap: info['wrong_cap'] += 1
            if not (x['n_tokens'] == len(x['gen_ids']) == len(x['margins']) == len(x['lps']) == len(x['ents'])) or not x['gen_ids']: info['bad_signals'] += 1
            if x['engine'] not in ('p98-packed-' + g, 'p98g-packed-' + g) or x['path'] != 'packed'   # PI 12-12: engine98g rows (exec_4 move, accepted) carry 'p98g-': info['not_packed_engine'] += 1
            r = score(x, cap, tok); m = np.array(x['margins']); e = np.array(x['ents']); l = np.array(x['lps'])
            C[g][i] = dict(id=i, group=g, part=p, level=x['level'], gold=x['gold'], answer=r['answer'], acc=int(r['correct']), ftype=r['ftype'], cap_hit=int(r['hit_cap']), closed=int(bool(r['think_closed'])),
                           n_tokens=x['n_tokens'], prompt_len=x['prompt_len'], rep=float(repeat_ratio(x['gen_ids'])), margin_median=float(np.median(m)), low_margin=float((m < .5).mean()), ent_mean=float(e.mean()),
                           lp_mean=float(l.mean()), tail_margin_median=float(np.median(m[-1000:])), tail_ent_mean=float(e[-1000:].mean()), engine=x['engine'], B=x['B'], text_head=x['text'][:300], text_tail=x['text'][-800:],
                           fp_bin=fpbin[i], fp_total=fptot[i], raw=fn)
        info['missing'] = len({q['id'] for q in ITEMS[p] if q['id'] in keep} - seen); inv[f'{g}/{p}'] = dict(info)
short = {g: len(d) for g, d in C.items() if len(d) != len(keep)}
bad = {k: v for k, v in inv.items() if any(v.get(f, 0) for f in ('foreign', 'duplicate', 'gold_or_idx_mismatch', 'wrong_cap', 'bad_signals', 'not_packed_engine'))}
ids = sorted(set.intersection(*[set(d) for d in C.values()])) if all(C.values()) else []
if not ids: print('no common items', short); sys.exit(4)
bins_present = [b for b in BINS if any(fpbin[i] == b for i in ids)]
mbk = {b: KV_B_PER_TOKEN * float(np.mean([fptot[i] for i in ids if fpbin[i] == b])) / 1e6 for b in bins_present}
acc = {g: {i: C[g][i]['acc'] for i in ids} for g in ARMS}
unit = lambda i, X: 100 * ((acc['R'][i] - acc[X][i]) / (MB_S if X == 'S' else MB_SB) - (acc['R'][i] - acc['K'][i]) / mbk[fpbin[i]])
GROUP_OF = {}
if bins_present:
    GROUP_OF = dict(shortest_bin=bins_present[0] if bins_present[0] != 'cap' else None, longest_bin=[b for b in bins_present if b != 'cap'][-1] if [b for b in bins_present if b != 'cap'] else None)
with open(f'{a.dest}/per_unit.jsonl', 'w') as pu, open(f'{a.dest}/outputs.jsonl', 'w') as ou:
    for g in ARMS:
        for i in ids:
            z = C[g][i]; ou.write(json.dumps(z) + '\n')
            by = dict(level=z['level'], part=z['part'], length_bin=fpbin[i], finished='capped' if z['cap_hit'] else 'finished', failure=z['ftype'],
                      transition_vs_R=('capped' if C['R'][i]['cap_hit'] else 'correct' if C['R'][i]['acc'] else 'finished_wrong') + '->' + ('capped' if z['cap_hit'] else 'correct' if z['acc'] else 'finished_wrong'))
            for mt, k in (('acc', 'acc'), ('cap', 'cap_hit'), ('tokens', 'n_tokens')): pu.write(json.dumps(dict(metric=mt, group=g, unit=i, value=z[k], by=by)) + '\n')
    for i in ids:
        by = dict(length_bin=fpbin[i], level=C['R'][i]['level'], part=C['R'][i]['part'])
        for gname, X in (('', 'S'), ('Sb_', 'Sb')):
            v = unit(i, X)
            pu.write(json.dumps(dict(metric='d_per_mb' if X == 'S' else 'dSb_per_mb', group='all_bins', unit=i, value=v, by=by)) + '\n')
            for nm in ('shortest_bin', 'longest_bin'):
                if GROUP_OF.get(nm) == fpbin[i]: pu.write(json.dumps(dict(metric='d_per_mb' if X == 'S' else 'dSb_per_mb', group=nm, unit=i, value=v, by=by)) + '\n')
            pu.write(json.dumps(dict(metric='d_per_mb' if X == 'S' else 'dSb_per_mb', group='bin_' + fpbin[i], unit=i, value=v, by=by)) + '\n')

# ---------------------------------------------------------------- per-bin d(b), paired bootstrap, Holm, MDD
rng = np.random.default_rng(0); nd = NormalDist(); z80 = nd.inv_cdf(.8)
def boot_bin(b, X, mb_x):
    k = [i for i in ids if fpbin[i] == b]; n = len(k)
    R = np.array([acc['R'][i] for i in k], float); K = np.array([acc['K'][i] for i in k], float); Xa = np.array([acc[X][i] for i in k], float); T = np.array([fptot[i] for i in k], float)
    f = lambda r, kk, xx, t: 100 * ((r - xx).mean() / mb_x - (r - kk).mean() / (KV_B_PER_TOKEN * t.mean() / 1e6))
    d = f(R, K, Xa, T); ix = rng.integers(0, n, (a.boot, n)); bs = np.array([f(R[j], K[j], Xa[j], T[j]) for j in ix]) if n > 1 else np.array([d])
    p = float(min(1., 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1. / a.boot))
    cs = lambda r, x: 100 * (r - x).mean(); costX = cs(R, Xa); costK = cs(R, K)
    return dict(n=n, d=float(d), se=float(bs.std(ddof=1)) if n > 1 else float('nan'), lo95=float(np.quantile(bs, .025)), hi95=float(np.quantile(bs, .975)), p=p, cost_X=float(costX), cost_K=float(costK),
                mb_X=mb_x, mb_K=KV_B_PER_TOKEN * float(T.mean()) / 1e6, total_len_mean=float(T.mean()), R_acc=float(R.mean()), K_acc=float(K.mean()), X_acc=float(Xa.mean()), bs=bs)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda j: ps[j]); adj = [None] * len(ps); run = 0.
    for r, j in enumerate(o): run = max(run, min(1., (len(ps) - r) * ps[j])); adj[j] = run
    return adj
RES = {}
for X, mb_x in (('S', MB_S), ('Sb', MB_SB)):
    rows = {b: boot_bin(b, X, mb_x) for b in bins_present}; lb = [b for b in bins_present]; m = len(lb)
    adj = holm([rows[b]['p'] for b in lb]); zc = nd.inv_cdf(1 - .05 / (2 * m))
    for b, ap_ in zip(lb, adj):
        r = rows[b]; r['p_holm'] = ap_; r['mdd'] = float((zc + z80) * r['se']); r['lo_holm'] = float(np.quantile(r['bs'], .025 / m)); r['hi_holm'] = float(np.quantile(r['bs'], 1 - .025 / m))
        r['resolved_neg'] = bool(r['d'] < 0 and ap_ < .05 and abs(r['d']) >= r['mdd']); r['resolved_pos'] = bool(r['d'] > 0 and ap_ < .05 and abs(r['d']) >= r['mdd']); del r['bs']
    RES[X] = rows
def decide(rows):
    lens = [b for b in LEN_BINS if b in rows]
    if not lens: return 'INCONCLUSIVE'
    if rows[lens[0]]['resolved_neg'] and rows[lens[-1]]['resolved_pos']: return 'FLIP'
    if all(rows[b]['resolved_pos'] for b in lens) and len(lens) == len(LEN_BINS): return 'KV-ALWAYS'
    return 'INCONCLUSIVE'
# known answers of the rule (synthetic rows)
_r = lambda neg, pos: dict(resolved_neg=neg, resolved_pos=pos)
assert decide({'<4K': _r(True, False), '4-8K': _r(False, False), '8-16K': _r(False, True), '16-32K': _r(False, True)}) == 'FLIP'
assert decide({b: _r(False, True) for b in LEN_BINS}) == 'KV-ALWAYS' and decide({b: _r(False, b != '4-8K') for b in LEN_BINS}) == 'INCONCLUSIVE'
pooled = {}
for X, mb_x in (('S', MB_S), ('Sb', MB_SB)):
    pooled[X] = dict(cost_pts=100 * float(np.mean([acc['R'][i] - acc[X][i] for i in ids])), cost_per_mb=100 * float(np.mean([acc['R'][i] - acc[X][i] for i in ids])) / mb_x)
pooled['K'] = dict(cost_pts=100 * float(np.mean([acc['R'][i] - acc['K'][i] for i in ids])), cost_per_mb_mean_len=100 * float(np.mean([acc['R'][i] - acc['K'][i] for i in ids])) / (KV_B_PER_TOKEN * float(np.mean([fptot[i] for i in ids])) / 1e6))
rec = dict(rule='FLIP = d<0 resolved in <4K and d>0 resolved in 16-32K; KV-ALWAYS = d>0 resolved in every length bin; else INCONCLUSIVE (resolved = Holm p<.05 and |d|>=MDD)', label=decide(RES['S']), label_Sb=decide(RES['Sb']), bins=RES, pooled=pooled, MB=dict(S=MB_S, Sb=MB_SB, K_per_bin=mbk, bytes_file=a.bytes), n_items=len(ids), smoke=a.smoke,
           detectable_note='a bin side is resolved only if Holm p < .05 and |d| >= MDD (80% power, Holm level)', analyzer_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
json.dump(rec, open(f'{a.dest}/verdict_record.json', 'w'), indent=1)
mean = lambda v: float(np.mean(v)) if len(v) else float('nan')
def summ(Z):
    return dict(n=len(Z), acc=mean([z['acc'] for z in Z]), cap=mean([z['cap_hit'] for z in Z]), closed=mean([z['closed'] for z in Z]), tokens_mean=mean([z['n_tokens'] for z in Z]),
                tokens_median=float(np.median([z['n_tokens'] for z in Z])) if Z else None, ftype=dict(collections.Counter(z['ftype'] for z in Z)), rep_mean_capped=mean([z['rep'] for z in Z if z['cap_hit']]),
                rep_mean_finished=mean([z['rep'] for z in Z if not z['cap_hit']]), margin_median=mean([z['margin_median'] for z in Z]), low_margin=mean([z['low_margin'] for z in Z]), ent=mean([z['ent_mean'] for z in Z]),
                lp=mean([z['lp_mean'] for z in Z]), tail_margin=mean([z['tail_margin_median'] for z in Z]), tail_ent=mean([z['tail_ent_mean'] for z in Z]))
json.dump(dict(arms={g: summ([C[g][i] for i in ids]) for g in ARMS}, by_bin={g: {b: summ([C[g][i] for i in ids if fpbin[i] == b]) for b in bins_present} for g in ARMS},
               by_level={g: {str(l): summ([C[g][i] for i in ids if C[g][i]['level'] == l]) for l in sorted({C[g][i]['level'] for i in ids}, key=str)} for g in ARMS}), open(f'{a.dest}/metrics.json', 'w'), indent=1)
json.dump(dict(rows=inv, short=short, problems=bad, B={g: sorted({z['B'] for z in d.values()}) for g, d in C.items()}, engines={g: sorted({z['engine'] for z in d.values()}) for g, d in C.items()}), open(f'{a.dest}/inventory.json', 'w'), indent=1)
pc = lambda v: '-' if v != v else f'{100 * v:.1f}'
L = [f'## Verdict (S arm, GGA@44): {rec["label"]}; (Sb arm, bf16): {rec["label_Sb"]}', f'MB freed per sequence: S {MB_S:.2f}, Sb {MB_SB:.2f}; K = 2,048 B x mean total length per bin: ' + ', '.join(f'{b} {v:.1f}' for b, v in mbk.items()), '',
     '## d(b) per bin, points per MB (negative = state cheaper per MB)', '', '| state arm | bin | n | R / K / X acc % | cost_X pts | cost_K pts | MB_X | MB_K | d | 95% | Holm-level interval | p (Holm) | MDD | resolved |', '|' + '---|' * 14]
for X in ('S', 'Sb'):
    for b in bins_present:
        r = RES[X][b]; L.append(f"| {X} | {b} | {r['n']} | {pc(r['R_acc'])} / {pc(r['K_acc'])} / {pc(r['X_acc'])} | {r['cost_X']:+.1f} | {r['cost_K']:+.1f} | {r['mb_X']:.1f} | {r['mb_K']:.1f} | {r['d']:+.3f} | [{r['lo95']:+.3f}, {r['hi95']:+.3f}] | [{r['lo_holm']:+.3f}, {r['hi_holm']:+.3f}] | {r['p_holm']:.3f} | {r['mdd']:.3f} | {'neg' if r['resolved_neg'] else 'pos' if r['resolved_pos'] else 'no'} |")
L += ['', '## Arms (n common items; capped = 0)', '', '| arm | n | acc | cap % | closed % | tokens mean / median | failure types | rep capped / finished | margin med | low-margin % | entropy | lp | tail1k margin / entropy |', '|' + '---|' * 13]
for g in ARMS:
    s = summ([C[g][i] for i in ids]); L.append(f"| {g} | {s['n']} | {pc(s['acc'])} | {pc(s['cap'])} | {pc(s['closed'])} | {s['tokens_mean']:.0f} / {s['tokens_median']:.0f} | {s['ftype']} | {s['rep_mean_capped']:.3f} / {s['rep_mean_finished']:.3f} | {s['margin_median']:.2f} | {pc(s['low_margin'])} | {s['ent']:.3f} | {s['lp']:.3f} | {s['tail_margin']:.2f} / {s['tail_ent']:.3f} |")
for nm, key in (('fp length bin', lambda i: fpbin[i]), ('part', lambda i: C['R'][i]['part']), ('level', lambda i: C['R'][i]['level'])):
    levels = sorted({key(i) for i in ids}, key=str) if nm != 'fp length bin' else bins_present
    L += ['', f'## By {nm}: n; acc % / cap % / mean tokens per arm', '', '| level | n | ' + ' | '.join(ARMS) + ' |', '|' + '---|' * (len(ARMS) + 2)]
    for lv in levels:
        k = [i for i in ids if key(i) == lv]; L.append(f'| {lv} | {len(k)} | ' + ' | '.join(f"{pc(mean([C[g][i]['acc'] for i in k]))} / {pc(mean([C[g][i]['cap_hit'] for i in k]))} / {mean([C[g][i]['n_tokens'] for i in k]):.0f}" for g in ARMS) + ' |')
L += ['', '## Transitions R state -> arm state (capped / correct / finished_wrong), per fp bin', '', '| arm | bin | transitions |', '|---|---|---|']
for g in ARMS[1:]:
    for b in bins_present:
        c = collections.Counter(); s_ = lambda z: 'capped' if z['cap_hit'] else 'correct' if z['acc'] else 'finished_wrong'
        for i in ids:
            if fpbin[i] == b: c[f'{s_(C["R"][i])}->{s_(C[g][i])}'] += 1
        L.append(f'| {g} | {b} | {dict(sorted(c.items()))} |')
L += ['', '## Pooled', '', json.dumps(pooled)]
open(f'{a.dest}/tables.md', 'w').write('\n'.join(L) + '\n')
print(rec['label'], rec['label_Sb'], 'short', short, 'problems', bad)
if short or bad: sys.exit(4)
if not a.smoke:
    json.dump(dict(run_ids=[f'E-0100-{g}-{p}' for g in ARMS for p in ITEMS], units_per_arm=len(keep)), open(f'{a.dest}/finalize.done', 'w'), indent=1)

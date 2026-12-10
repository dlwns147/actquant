"""E-0096 finalize: python finalize96.py <raw> <dest>. Scores every row with E-0087 finalize87.score (E-0090's scorer; cap 32,768; capped runs score 0), writes per_unit.jsonl
({metric, group, unit, value, by:{level, length_bin, finished}}), outputs.jsonl, tables.md (per arm: acc, finish, cap, closed-think, tokens; per level; per length bin; paired
FP - arm bootstrap 95% (10k) with Holm over the 3 KV arms; change vs E-0090 phase A rows), results/layout.md (measured peak, layout bytes per arm). Exit 4 if an arm is short."""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from transformers import AutoTokenizer
raw, dest = sys.argv[1], sys.argv[2]; os.makedirs(dest, exist_ok=True); E = '/SSD/actquant_rloop/work/rloop/experiments'; ARMS = ['fp', 'kv4', 'kv3', 'kv2p']; GN = dict(fp='fp', kv4='w4kv4', kv3='w4kv3', kv2p='w4kv2pace'); CAP = 32768   # GN = per_unit group names (prereg predictions use fp / w4kv4)
tok = AutoTokenizer.from_pretrained(os.environ['M4B']); its = json.load(open(f'{E}/E-0090/results/items/items.json')); ids = [x['id'] for x in its]
C, short = {}, []
for arm in ARMS:
    fn = f'{raw}/{arm}.jsonl'
    if not os.path.exists(fn): short.append(f'{arm}: no file'); continue
    C[arm] = {}
    for l in open(fn):
        x = json.loads(l); r = score(x, CAP, tok); m = np.array(x['margins'])
        x.update(acc=int(r['correct']), ftype=r['ftype'], answer=r['answer'], cap_hit=int(r['hit_cap']), closed=int(bool(r['think_closed'])), finish=int(r['ftype'] in ('correct', 'wrong_answer')), margin_median=float(np.median(m)), low_margin=float((m < .5).mean()))
        C[arm][x['id']] = x
    if len(C[arm]) != 200: short.append(f'{arm}: {len(C[arm])} of 200')
ref = {}   # E-0090 phase A rows (no rotation, AWQ-only W4, HF generate)
for l in open(f'{E}/E-0090/results/per_unit_A200.jsonl'):
    z = json.loads(l)
    if z['metric'] == 'acc': ref.setdefault(z['group'], {})[z['unit']] = z['value']
bins = [0, 4096, 8192, 16384, 32767, 10 ** 9]; bn = lambda n: ['<4K', '4-8K', '8-16K', '16-32K', 'cap'][max(i for i in range(5) if n >= bins[i])] if n < CAP else 'cap'
def paired(a, b, boot=10000):
    k = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in k], float); bs = d[np.random.default_rng(0).integers(0, len(d), (boot, len(d)))].mean(1)
    return dict(n=len(k), diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), lo_h=float(np.quantile(bs, .0083)), hi_h=float(np.quantile(bs, .9917)), a_only=int((d > 0).sum()), b_only=int((d < 0).sum()))
with open(f'{dest}/per_unit.jsonl', 'w') as pu, open(f'{dest}/outputs.jsonl', 'w') as ou:
    for arm, d in C.items():
        for x in d.values():
            by = dict(level=x['level'], length_bin=bn(x['n_tokens']), finished='closed' if x['closed'] and not x['cap_hit'] else 'capped_or_open', arm=arm)
            for mt, k in (('accuracy', 'acc'), ('finish', 'finish'), ('cap', 'cap_hit'), ('closed_think', 'closed'), ('tokens', 'n_tokens')): pu.write(json.dumps(dict(metric=mt, group=GN[arm], unit=x['id'], value=x[k], by=by)) + '\n')
            ou.write(json.dumps({**{k: x[k] for k in ('arm', 'id', 'level', 'gold', 'answer', 'acc', 'ftype', 'finish', 'closed', 'cap_hit', 'n_tokens', 'prompt_len', 'margin_median', 'low_margin')}, 'text_head': x['text'][:300], 'text_tail': x['text'][-800:]}) + '\n')
pct = lambda v: f'{100 * v:.1f}'; mean = lambda v: float(np.mean(v)) if len(v) else float('nan'); L = ['## Main (cap 32,768; capped runs score 0)', '', '| arm | n | acc | finish | closed-think | cap rate | tokens mean / median | ftypes |', '|---|---|---|---|---|---|---|---|']
for arm, d in C.items():
    Z = list(d.values()); L.append(f"| {arm} | {len(Z)} | {pct(mean([z['acc'] for z in Z]))} | {pct(mean([z['finish'] for z in Z]))} | {pct(mean([z['closed'] for z in Z]))} | {pct(mean([z['cap_hit'] for z in Z]))} | {mean([z['n_tokens'] for z in Z]):.0f} / {np.median([z['n_tokens'] for z in Z]):.0f} | {dict(collections.Counter(z['ftype'] for z in Z))} |")
acc = {a: {i: z['acc'] for i, z in d.items()} for a, d in C.items()}
L += ['', '## Paired FP - arm (points; bootstrap 95%; Holm-3 interval alpha .05/3 = .0167 in braces; fp-only / arm-only)', '', '| arm | diff [95%] {Holm} | fp-only / arm-only | E-0090 no-rotation row FP - arm | change (this - E-0090) |', '|---|---|---|---|---|']
for arm in ('kv4', 'kv3', 'kv2p'):
    if 'fp' in acc and arm in acc:
        p = paired(acc['fp'], acc[arm]); r0 = ref.get({'kv2p': 'kv2'}.get(arm, arm)); q = paired(ref['fp'], r0) if r0 and 'fp' in ref else None
        L.append(f"| {arm} | {100 * p['diff']:+.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] {{{100 * p['lo_h']:+.1f}, {100 * p['hi_h']:+.1f}}} | {p['a_only']} / {p['b_only']} | {'-' if not q else f'{100 * q['diff']:+.1f}'} | {'-' if not q else f'{100 * (p['diff'] - q['diff']):+.1f}'} |")
L += ['', '## Per level (acc / cap rate / median tokens)', '', '| level | ' + ' | '.join(C) + ' |', '|' + '---|' * (len(C) + 1)]
for lv in sorted({x['level'] for x in its}):
    L.append(f'| {lv} | ' + ' | '.join((lambda Z: f"{pct(mean([z['acc'] for z in Z]))} / {pct(mean([z['cap_hit'] for z in Z]))} / {np.median([z['n_tokens'] for z in Z]):.0f} (n {len(Z)})")([z for z in d.values() if z['level'] == lv]) for d in C.values()) + ' |')
L += ['', '## Per output-length bin (n / acc)', '', '| bin | ' + ' | '.join(C) + ' |', '|' + '---|' * (len(C) + 1)]
for b in ['<4K', '4-8K', '8-16K', '16-32K', 'cap']:
    L.append(f'| {b} | ' + ' | '.join((lambda Z: f"{len(Z)} / {pct(mean([z['acc'] for z in Z]))}" if Z else '0 / -')([z for z in d.values() if bn(z['n_tokens']) == b]) for d in C.values()) + ' |')
L += ['', '## Measured peak and layout bytes (GiB; state at codec bytes, Q-037)', '', '| arm | B | peak GiB | w4 packed | other weights | KV alloc | state fp32 alloc | state at codec | total at codec | err |', '|' + '---|' * 10]
for arm in ARMS:
    fn = f'{raw}/timing_{arm}.jsonl'
    if not os.path.exists(fn): continue
    for t in map(json.loads, open(fn)):
        g = t['layout_gib']; f = lambda k: '-' if g[k] is None else f'{g[k]:.2f}'
        L.append(f"| {arm} | {t['B']} | {t['peak_gib']:.1f} | {f('w4_packed')} | {f('other_weights')} | {f('kv_alloc')} | {f('state_alloc_fp32')} | {f('state_at_codec')} | {f('total_codec')} | {t['err']} |")
open(f'{dest}/tables.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
if short: print('SHORT', short); sys.exit(4)
open(f'{dest}/finalize.done', 'w').write(json.dumps(dict(raw=raw, arms=list(C), run_ids=['E-0096-L5', 'E-0096-L7'])) + '\n')

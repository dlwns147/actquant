"""E-0106 sanity (host python3): smoke A0 rows vs E-0099 hybrid fp probe rows on the same items (E-0099 thr2 hybrid_fp_rtx: greedy, bf16 weights + bf16 KV;
E-0106 A0: W4 awqclipstd + bf16 KV, greedy for these non-thinking cells -> agreement expected high, not exact). Also: smoke summary per arm x cell.
  python3 code/sanity106.py  -> results/smoke/smoke.md"""
import glob, json, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E99 = f'{HERE}/../E-0099/results/probes/thr2/hybrid_fp_rtx.jsonl'
rows = {}
for f in glob.glob(f'{HERE}/results/smoke/rows/*/*.jsonl'):
    arm = os.path.basename(f)[:-6]
    if arm.startswith('timing'): continue
    for l in open(f):
        r = json.loads(l); rows[(arm, r['id'])] = r
L = ['# E-0106 smoke (2 items per cell, caps <= 1024, engine98i g32; NOT estimates)', '', '## rows per arm x cell: score / n_gen / hit_cap / MB per sequence', '',
     '| cell | id | ' + ' | '.join(['A0', 'K4', 'K3', 'K2', 'S5', 'K2S5']) + ' |', '|---|---|' + '---|' * 6]
ids = sorted({(r['cell'], i) for (a, i), r in rows.items()})
for cell, i in ids:
    def c(a):
        r = rows.get((a, i))
        if not r: return ''
        v = (r.get('score') or {}).get('value')
        return f"{'-' if v is None else round(v, 2)} / {r['n_gen']}{'c' if r['hit_cap'] else ''} / {r['bytes'] / 1e6:.0f}"
    L.append(f'| {cell} | {i[-28:]} | ' + ' | '.join(c(a) for a in ['A0', 'K4', 'K3', 'K2', 'S5', 'K2S5']) + ' |')
L += ['', '## throughput (timing records)', '', '| cell | arm | tag | n | B | Tmax | sec | gen tok/s | in tokens | peak GiB | gpu |', '|---|---|---|---|---|---|---|---|---|---|---|']
for f in sorted(glob.glob(f'{HERE}/results/smoke/rows/*/timing_*.jsonl')):
    for l in open(f):
        t = json.loads(l)
        L.append(f"| {t['cell']} | {t['arm']} | {t['tag']} | {t['n']} | {t['B']} | {t['Tmax']} | {t['sec']:.1f} | {t['tok_per_s']:.0f} | {t['in_tokens']} | {t['peak_gib']:.1f} | {t['gpu'][-24:]} |")
if os.path.exists(E99):
    e = {}
    for l in open(E99):
        r = json.loads(l); e[r['id']] = r
    L += ['', '## A0 vs E-0099 hybrid fp (thr2, greedy) on the same items', '', '| id | same text | first diff char | A0 n_gen | fp n_gen |', '|---|---|---|---|---|']
    same = tot = 0
    for (a, i), r in sorted(rows.items()):
        if a != 'A0' or i not in e: continue
        t1, t2 = r['text'], e[i]['text']; k = next((j for j, (x, y) in enumerate(zip(t1, t2)) if x != y), min(len(t1), len(t2)))
        s = t1 == t2 or (r['hit_cap'] and t2.startswith(t1)); same += s; tot += 1
        L.append(f"| {i} | {s} | {k} | {r['n_gen']} | {e[i]['n_tokens']} |")
    L.append(f'\nidentical (or A0 a capped prefix): {same} / {tot}')
os.makedirs(f'{HERE}/results/smoke', exist_ok=True)
open(f'{HERE}/results/smoke/smoke.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

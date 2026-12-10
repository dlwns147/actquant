"""smoke check for run91hq.py: B=1 vs B=2 rows must have identical gen_ids and margins on the 4 smoke items; writes results/smoke/smoke_hq_<arm>.md; exit 1 if not identical."""
import json, sys
arm, d = sys.argv[1], sys.argv[2]
R = lambda t: {r['id']: r for r in map(json.loads, open(f'{d}/hybrid/{arm}_B{t}.jsonl'))}
a, b = R(1), R(2); ids = sorted(a); ok = ids == sorted(b) and len(ids) == 4
same = {i: a[i]['gen_ids'] == b[i]['gen_ids'] and a[i]['margins'] == b[i]['margins'] for i in ids if i in b}
tm = [json.loads(l) for t in (1, 2) for l in open(f'{d}/hybrid/timing_{arm}_B{t}_0of1.jsonl')]
L = [f'## smoke_hq {arm}: 4 items (2 per cell), cap 64, B=1 vs B=2', f'expected: 4 / 4 identical (tokens and margins); actual: {sum(same.values())} / {len(same)}; tolerance 0 (bitwise).',
     f'rows B1 {len(a)}, B2 {len(b)}; non-finite margins: {sum(any(m != m for m in r["margins"]) for r in list(a.values()) + list(b.values()))}',
     f'layout / peak (first attempt per B): ' + '; '.join(f"B={t['B']} {t['cell']} peak {t['peak_gib']:.2f} GiB layout_codec {t['layout_gib']['total_codec']:.2f} GiB" for t in tm if t['layout_gib']['total_codec'])]
open(f'/SSD/actquant_rloop/work/rloop/experiments/E-0091/results/smoke/smoke_hq_{arm}.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
sys.exit(0 if ok and all(same.values()) else 1)

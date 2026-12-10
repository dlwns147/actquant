"""smoke check: per arm B=1 vs B=4 rows identical (tokens + margins) on 4 items; scorer on smoke rows; writes results/smoke/smoke.md body."""
import json, sys, os
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from transformers import AutoTokenizer
d = '/SSD/actquant_rloop/E-0096/smoke'; tok = AutoTokenizer.from_pretrained(os.environ['M4B']); out = []; ok = True
for arm in sys.argv[1:]:
    R = lambda t: {r['id']: r for r in map(json.loads, open(f'{d}/{arm}_B{t}.jsonl'))}
    a, b = R(1), R(4); same = {i: a[i]['gen_ids'] == b[i]['gen_ids'] and a[i]['margins'] == b[i]['margins'] for i in a if i in b}
    tm = [json.loads(l) for t in (1, 4) for l in open(f'{d}/timing_{arm}_B{t}.jsonl')]
    sc = [score(x, 64, tok) for x in a.values()]
    out += [f'### {arm}: B=1 vs B=4, 4 items, cap 64', f'expected 4/4 identical (tokens and margins), tolerance 0; actual {sum(same.values())}/{len(same)} (rows {len(a)} / {len(b)}); nonfinite margins {sum(any(m != m for m in r["margins"]) for r in list(a.values()) + list(b.values()))}',
            f'scorer on smoke rows (cap 64): ftypes {[r["ftype"] for r in sc]}, hit_cap {[bool(r["hit_cap"]) for r in sc]}', 'layout/peak: ' + '; '.join(f"B={t['B']} peak {t['peak_gib']:.2f} GiB codec-layout {t['layout_gib']['total_codec']:.2f} GiB" for t in tm)]
    ok &= len(same) == 4 and all(same.values())
print('\n'.join(out)); open('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/smoke/smoke_body.md', 'a').write('\n'.join(out) + '\n'); sys.exit(0 if ok else 1)

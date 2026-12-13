"""E-0117 Stage A prefixes (rule fixed before any measurement).
Traces: E-0115 PK pilot rows (/SSD/actquant_rloop/E-0115/rows/PK_pt.jsonl; vLLM fake-quant PK arm, Qwen3.5-4B W4 awqclipstd) on E-0113
calib113 items = MATH TRAIN, disjoint from every E-0111 item (prep113 checks pool111_math = the 'pm' set). Eligible: stopped (not capped),
n_gen >= 4096 + 512 + 1.
Prefix = (trace, n): the first n generated tokens are history; the next 512 trace tokens are scored. n in [4096, min(12288, n_gen - 513)],
total length t = prompt_len + n a multiple of 128 (n rounded down). Per trace two candidates at 1/3 and 2/3 of its valid range; order = all
first candidates (traces sorted by (id, k)), then second candidates in the same order (dropped when n2 < n1 + 512); the first 96 are used.
usage: python prep117.py <PK_pt.jsonl> <calib113.json> <out.json>"""
import json, sys
rows_f, items_f, out = sys.argv[1:4]
items = {x['id']: x for x in json.load(open(items_f))}
tr = [json.loads(l) for l in open(rows_f)]
tr = [r for r in tr if r['id'].startswith('mathtrain|') and not r['hit_cap'] and r['n_gen'] >= 4096 + 513 and r['id'] in items]
dd = {}
for r in tr: dd.setdefault((r['id'], r['k']), r)              # duplicate (id, k) rows in PK_pt (re-run shards): first row kept
ndup = len(tr) - len(dd); tr = sorted(dd.values(), key=lambda r: (r['id'], r['k'])); print('duplicate rows dropped', ndup)
first, second = [], []
for r in tr:
    P = r['prompt_len']; lo, hi = 4096, min(12288, r['n_gen'] - 513)
    for frac, dst in ((1 / 3, first), (2 / 3, second)):
        n = int(lo + frac * (hi - lo)); n = (P + n) // 128 * 128 - P
        if n < lo: n += 128
        assert lo <= n <= hi and (P + n) % 128 == 0, (r['id'], n)
        if dst is second and n < first[-1]['n'] + 512: continue      # second window must not overlap the first's scored 512 tokens
        dst.append(dict(key=f"{r['id']}#k{r['k']}#n{n}", id=r['id'], k=r['k'], idx=r['idx'], P=P, n=n, t=P + n, n_gen=r['n_gen']))
pre = (first + second)[:96]
assert len({p['key'] for p in pre}) == len(pre)
json.dump(dict(rule=__doc__.split('usage:')[0], n_traces=len(tr), n_items=len({r['id'] for r in tr}), prefixes=pre), open(out, 'w'), indent=0)
print(len(tr), 'traces', len({r['id'] for r in tr}), 'items ->', len(pre), 'prefixes; t range', min(p['t'] for p in pre), max(p['t'] for p in pre))

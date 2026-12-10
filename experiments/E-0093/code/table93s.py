"""E-0093 step 9: speed table. tok/s of engine93s (results/s9/bench93s*.json) vs engine93x (results/s6/bench93x.json) and engine85 (s9 run),
achieved KV bandwidth = packed KV bytes read per step (codes + bf16 scale / min, group 128, 8 kv heads x 36 layers, per row ctx tokens)
/ profiled attention GPU time.   python code/table93s.py > results/s9/table.md"""
import json, glob
from accept93x_cfgs import CFGS
def bpt(cfg):   # bytes per token (all layers, heads)
    kb, vb = CFGS[cfg]; return sum(8 * (128 * k / 8 + 128 * v / 8 + 8) for k, v in zip(kb, vb))
old = {(r['cfg'], r['B'], r['ctx']): r for r in json.load(open('results/s6/bench93x.json')) if r['engine'] == 'e93x'}
rows = []
for f in sorted(glob.glob('results/s9/bench93s*.json')):
    for r in json.load(open(f)):
        if f.endswith('bench93s.json') and r['cfg'] == 'mixB' and glob.glob('results/s9/bench93s_mixB.json'): continue   # superseded (tile fix)
        rows.append(r)
print('| engine | cfg | B | ctx | tok/s | ms/step | GPU ms/step attn / gemm / other | KV GB/step | KV GB/s (attn) | e93x tok/s | x e93x | peak GiB |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    if 'error' in r: print(f"| {r['engine']} | {r['cfg']} | {r['B']} | {r['ctx']} | {r['error']} | | | | | | | |"); continue
    p = (r.get('prof') or {}).get('gpu_ms_per_step', {}); o = old.get((r['cfg'], r['B'], r['ctx']), {})
    kvgb = r['B'] * r['ctx'] * bpt(r['cfg']) / 1e9 if r['engine'] != 'e85' else None
    bw = kvgb / (p['attn'] / 1e3) if kvgb and p.get('attn') else None
    ox = o.get('tok_per_s')
    print(f"| {r['engine']} | {r['cfg']} | {r['B']} | {r['ctx']} | {r['tok_per_s']:.0f} | {r['sec_per_step']*1e3:.1f} | {p.get('attn', '-')} / {p.get('gemm', '-')} / {p.get('other', '-')} | "
          f"{'' if kvgb is None else f'{kvgb:.2f}'} | {'' if bw is None else f'{bw:.0f}'} | {'' if not ox else f'{ox:.0f}'} | {'' if not ox else f'{r['tok_per_s'] / ox:.1f}'} | {r['peak_gib']:.1f} |")

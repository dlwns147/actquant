"""E-0126 p1 summary (stdlib only): bench timing files + codec-oracle json + kernel bench json -> markdown.
usage: python3 sum126.py <results/p1 dir>   (bench/timing_*.jsonl, known*/known_*.json, bench126*.json)"""
import glob, json, os, sys

d = sys.argv[1]
print('#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)')
print('| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |')
print('|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{d}/bench/timing_*.jsonl')):
    r = [json.loads(l) for l in open(f)][-1]
    tr = [x for x in r.get('trace', []) if x[0] <= 601][1:]
    e3 = [x for x in tr if x[1] >= 0.95 * r['MF'] and x[2] > 100][:3]
    ms = round(sum(x[1] * 1000 / x[2] for x in e3) / max(1, len(e3)), 1)
    y = (r.get('e98i') or {}).get('e98y', {}) if isinstance(r.get('e98i'), dict) else {}
    print(f"| {r['arm']} | {r['MF']} | {r['peak_gib']:.1f} | {' / '.join(str(round(x[2])) for x in e3)} | {ms} | {round(r['tok_per_s'])} | {round(r.get('prefill_s', 0) or 0)} | {r.get('gpu', '')[:22]} | "
          f"{ {k: y.get(k) for k in ('fq', 'fd', 'one', 'plan_hist')} } |")
print('\n#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)')
print('| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |')
print('|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{d}/known*/known_*.json')):
    r = json.load(open(f)); y, o = r['ycmp'], r['orc']
    by = ', '.join(f"{k} {v}/{y['numel'].get(k)}" for k, v in y['bytes'].items()) if y['calls'] else 'n/a (width 32)'
    print(f"| {os.path.basename(os.path.dirname(f))}/{r['arm']} | {r['stats']['y']} | {by} | {y['o_differ']} / {y['o_values']}, {y['o_max_abs']:.2g} | "
          f"{o['q_differ']} / {o['q_values']}, {o['q_heads_differ']} / {o['q_heads']}, {o['q_code_step_max']:.3g} | {o['f32_differ']} / {o['f32_values']}, {o['f32_max_abs']:.3g} ({o['f32_ref_max']:.3g}) |")
for f in sorted(glob.glob(f'{d}/bench126*.json')):
    r = json.load(open(f)); print(f"\n#### {os.path.basename(f)} ({r['gpu']})"); print('eq', json.dumps(r['eq'])); print('ms', json.dumps(r['ms'])); print('plans', json.dumps({k: v.get('ms_step') for k, v in r['plans'].items()})); print('best_nw', json.dumps(r.get('best_nw', {}))); print('cls', json.dumps(r.get('cls', {})))

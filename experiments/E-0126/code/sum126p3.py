"""E-0126 p3 summary (stdlib only). usage: python3 sum126p3.py <copy of /data-store1/.../E-0126/p3> [<results/gs15/p3>] [log dir]
tok/s (bench/timing_*.jsonl, both dirs) + kernel bench json + codec oracle (known/*/known_*.json, kvh/known_be) + top-1 (acc/*.json) +
kvh126 unit oracle (kvh/unit.json) + engine logits compare lines (log E-0126-p3-kvh.log, '"all_equal"')."""
import glob, json, os, sys, subprocess

ds = [d for d in sys.argv[1:3] if os.path.isdir(d)]; logs = sys.argv[3] if len(sys.argv) > 3 else ''
for d in ds:
    print(f'\n### {d}')
    for d2 in (d, f'{d}/kvh'):
        if os.path.isdir(f'{d2}/bench'): sys.stdout.flush(); subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sum126.py'), d2])
    for f in sorted(glob.glob(f'{d}/known/*/known_*.json') + glob.glob(f'{d}/kvh/known_*/known_*.json')):
        r = json.load(open(f)); y, o = r['ycmp'], r['orc']
        by = ', '.join(f"{k} {v}/{y['numel'].get(k)}" for k, v in y['bytes'].items()) if y['calls'] else 'n/a (width 32)'
        print(f"| {os.path.relpath(os.path.dirname(f), d)}/{r['arm']} | {r['stats']['y']} | {by} | {y['o_differ']} / {y['o_values']}, {y['o_max_abs']:.2g} | "
              f"{o['q_differ']} / {o['q_values']}, {o['q_heads_differ']} / {o['q_heads']}, {o['q_code_step_max']:.3g} | {o['f32_differ']} / {o['f32_values']}, {o['f32_max_abs']:.3g} ({o['f32_ref_max']:.3g}) |")
    acc = sorted(glob.glob(f'{d}/acc/*.json'))
    if acc:
        print('\n#### top-1 vs vLLM fake-quant teacher (8 traces x 1,024 = 8,192 steps; bar 98 %)')
        print('| file | arm | steps | top-1 agree | disagree | ref margin <= 0.5 at disagree | mean / max abs dlogprob(top-1) | GPU | teacher |')
        print('|---|---|---|---|---|---|---|---|---|')
        for f in acc:
            r = json.load(open(f)); ti = r.get('teacher_info', {})
            print(f"| {os.path.basename(f)} | {r['arm']} | {r['steps']} | {100 * r['top1_agree']:.2f} % | {r['n_disagree']} | {r['ref_margin_le_0p5']} | "
                  f"{r['dlogprob_top1_mean_abs']:.3f} / {r['dlogprob_top1_max_abs']:.2f} | {r['gpu'][:16]} | {os.path.basename(r['teacher'])} ({ti.get('gpu', '')[:16]}) |")
    u = f'{d}/kvh/unit.json'
    if os.path.exists(u):
        r = json.load(open(u)); print(f"\n#### kvh126 unit oracle: all_bitwise = {r.get('all_bitwise')}")
        for k, v in r.items():
            if isinstance(v, dict): print(f"- {k}: bytes K {v['bytes_k']} V {v['bytes_v']}; " + '; '.join(f"{h} {json.dumps(x)}" for h, x in v['heads'].items()))
if logs:
    for f in sorted(glob.glob(f'{logs}/E-0126-p3-kvh*.log')):
        for l in open(f, errors='replace'):
            if '"all_equal"' in l or l.startswith('all_bitwise') or 'FAIL' in l: print('-', os.path.basename(f), l.strip()[:400])

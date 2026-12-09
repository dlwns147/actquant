"""E-0060 known-answer contrast through the production finalize.py: synthetic "gs15" rows = the stored A100 knap7 rows of
json_kv (100 items) with the score of the first K=10 correct items set to 0 and their output text changed, and the first nr <= 3
wrong items set to 1 (knap7 json_kv has 1 wrong item, so nr = 1). Expected: diff = (nr - 10) / 100 = -0.09, a100_only = 10, gs15_only = nr, agreement / text identity (90 - nr) / 100,
gen_ids identity 1.0 (gen_ids untouched), within = False (|diff| > 0.02). Also the Tango interval for b = c = 0, n = 100 must be
[-3.8415/103.8415, +3.8415/103.8415] = +-0.03699 (closed form).  python3 known_answer.py <scratch dir>"""
import json, os, subprocess, sys
S = sys.argv[1]; E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(f'{S}/raw/ka', exist_ok=True)
rows = [json.loads(x) for x in open('/SSD/actquant_rloop/work/rloop/experiments/E-0022/results/p1/knap7.jsonl')]
rows = [r for r in rows if r['task'] == 'json_kv']
nf = nr = 0
for r in rows:
    if r['score'] == 1.0 and nf < 10: r['score'] = 0.0; r['output'] += ' [flipped]'; nf += 1
    elif r['score'] == 0.0 and nr < 3: r['score'] = 1.0; r['output'] += ' [flipped]'; nr += 1
with open(f'{S}/raw/ka/knap7.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
subprocess.run([sys.executable, f'{E}/code/finalize.py', f'{S}/out', f'{S}/raw'], check=True)
m = json.load(open(f'{S}/out/metrics.json'))['table']['json_kv|knap7']
exp = dict(diff=(nr - 10) / 100, a100_only=10, gs15_only=nr, item_agreement=(100 - 10 - nr) / 100, text_identity=(100 - 10 - nr) / 100, genids_identity=1.0, within=False)
ok = {k: (abs(m[k] - v) < 1e-9 if isinstance(v, float) else m[k] == v) for k, v in exp.items()}
sys.argv = ['finalize.py']  # closed-form Tango check
src = open(f'{E}/code/finalize.py').read(); ns = {'math': __import__('math'), 'random': __import__('random')}
exec(src[src.index('Z = 1.959'):src.index('def mcnemar_exact')], ns)
t0 = ns['tango'](0, 0, 100); cf = ns['Z'] ** 2 / (100 + ns['Z'] ** 2)
ok['tango_b0c0'] = abs(t0[1] - cf) < 1e-6 and abs(t0[0] + cf) < 1e-6
res = dict(expected=exp, actual={k: m[k] for k in exp}, ci95=m['ci95'], mcnemar_p=m['mcnemar_exact_p'], tango_b0c0=t0, tango_closed_form=cf, checks=ok,
           pass_=all(ok.values()))
print(json.dumps(res, indent=1)); sys.exit(0 if res['pass_'] else 1)

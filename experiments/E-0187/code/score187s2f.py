"""E-0187 s2f (fresh generated Zebra, specs s2f_*): byte copy of the frozen score187s2.py with only the input glob (*_s2f_*) and output name (score187s2f.json) changed.
E-0187 stage-2 frozen scorer (CPU, in the container: tokenizer + E-0169 score169). Reads out/s2/{HX,Q9}_s2_*.jsonl (gen187 rows), scores every row with
E-0169 score169 (math: finalize87 path; zebra: tasks99 exact; capped = wrong; = dev185), pairs rows by rid (an item counts only when BOTH arms are present),
and reports per prereg_s2.md: primary = pooled paired accuracy difference Q9 - HX over all pairs with an item bootstrap 95 % CI (10,000 resamples,
numpy default_rng(0)); per task (math, zebra), per label (fresh, devfill), cap rate, finished-wrong rate (acc = 1 - cap - finished_wrong), discordant
counts; throughput (per arm and GPU type: tokens / decode wall, sustained >= 90 % live windows) and the allocation records.
Verdict (frozen): PASS iff pooled CI lower bound > 0 AND every task's point difference >= -2 pp; LOSS iff pooled CI upper bound < 0; else INCONCLUSIVE
(includes a positive point estimate whose CI reaches 0).
usage: score187s2.py OUTDIR  (writes OUTDIR/score187s2.json; inputs from /SSD/actquant_rloop/E-0187/out/s2)"""
import sys, json, os, glob, subprocess, numpy as np
from transformers import AutoTokenizer
od = sys.argv[1]; os.makedirs(od, exist_ok=True)
SRC = '/SSD/actquant_rloop/E-0187/out/s2'
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
rows = {}; info = {}
for f in sorted(glob.glob(f'{SRC}/*_s2f_*.jsonl')):
    arm = os.path.basename(f).split('_')[0]
    for l in open(f):
        if not l.strip(): continue
        r = json.loads(l); assert r['rid'] not in rows.setdefault(arm, {}), ('duplicate row', arm, r['rid']); rows[arm][r['rid']] = r
    if os.path.exists(f + '.info.json'): info[os.path.basename(f)] = json.load(open(f + '.info.json'))
sc = {}
for arm, R in rows.items():
    for task in ('math', 'zebra'):
        L = []
        for rid, r in R.items():
            m = r['meta']
            if m['task'] != task: continue
            g = r['gen']
            L.append(dict(model='hybrid', bench=task, task=task, arm=arm, seed=r['seed'], id=rid, idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not r['stopped'],
                          prompt_len=len(r['prompt_ids']), n_tokens=len(g), n_gen=len(g), text=tok.decode(g, skip_special_tokens=False)))
        if not L: continue
        fn = f'{od}/rows_{arm}_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); pu = f'{od}/pu_{arm}_{task}.jsonl'
        subprocess.run([sys.executable, '/SSD/actquant_rloop/E-0169/p3/score169.py', fn, '--task', task, '--out', pu], check=True)
        for l in open(pu):
            u = json.loads(l); sc[(arm, u['id'])] = (float(u['value']), bool(u['hit_cap']))
rng = np.random.default_rng(0)


def ci(d):
    d = np.asarray(d, float); b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return dict(m=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(d))


pairs = sorted(set(rows.get('HX', {})) & set(rows.get('Q9', {})))
meta = {rid: rows['HX'][rid]['meta'] for rid in pairs}
out = dict(n_rows=({a: len(R) for a, R in rows.items()}), n_pairs=len(pairs), missing=dict(HX_only=sorted(set(rows.get('HX', {})) - set(pairs))[:50],
           Q9_only=sorted(set(rows.get('Q9', {})) - set(pairs))[:50]), by={})
for name, sel in (('pooled', lambda m: True), ('math', lambda m: m['task'] == 'math'), ('zebra', lambda m: m['task'] == 'zebra'),
                  ('fresh', lambda m: m['label'] == 'fresh'), ('devfill', lambda m: m['label'] == 'devfill'),
                  ('devfill_math', lambda m: m['label'] == 'devfill' and m['task'] == 'math'), ('fresh_math', lambda m: m['label'] == 'fresh' and m['task'] == 'math')):
    ids = [i for i in pairs if sel(meta[i])]
    if not ids: continue
    z = {}
    for arm in ('HX', 'Q9'):
        acc = np.array([sc[(arm, i)][0] for i in ids]); cap = np.array([float(sc[(arm, i)][1]) for i in ids]); z[arm] = (acc, cap, 1 - acc - cap)
    d = z['Q9'][0] - z['HX'][0]
    out['by'][name] = dict(n=len(ids), acc_HX=float(z['HX'][0].mean() * 100), acc_Q9=float(z['Q9'][0].mean() * 100),
                           d_acc_pp={k: v * 100 if k != 'n' else v for k, v in ci(d).items()},
                           d_cap_pp={k: v * 100 if k != 'n' else v for k, v in ci(z['Q9'][1] - z['HX'][1]).items()},
                           d_finished_wrong_pp={k: v * 100 if k != 'n' else v for k, v in ci(z['Q9'][2] - z['HX'][2]).items()},
                           cap_HX=float(z['HX'][1].mean() * 100), cap_Q9=float(z['Q9'][1].mean() * 100),
                           discordant=dict(Q9_only=int(((z['Q9'][0] > 0.5) & (z['HX'][0] < 0.5)).sum()), HX_only=int(((z['HX'][0] > 0.5) & (z['Q9'][0] < 0.5)).sum())))
P = out['by'].get('pooled')
if P:
    lo, hi = P['d_acc_pp']['lo'], P['d_acc_pp']['hi']; tasks_ok = all(out['by'][t]['d_acc_pp']['m'] >= -2.0 for t in ('math', 'zebra') if t in out['by'])
    out['verdict'] = 'PASS' if (lo > 0 and tasks_ok) else ('LOSS' if hi < 0 else 'INCONCLUSIVE')
    out['verdict_detail'] = dict(pooled_lo=lo, pooled_hi=hi, tasks_ge_minus2=tasks_ok)
thr = {}
for fn, z in info.items():
    arm = fn.split('_')[0]; k = (arm, z.get('gpu'))
    t = thr.setdefault(f'{arm}|{z.get("gpu")}', dict(tokens=0, wall=0.0, sus_tok=0, sus_sec=0.0, jobs=0, alloc=z.get('alloc', {}).get('state_plus_queue')))
    t['tokens'] += z['tokens']; t['wall'] += z['decode_wall']; t['jobs'] += 1
    for w in z.get('tok_s_windows', []):
        if w['live'] >= 0.9 * z['rows']: t['sus_tok'] += w['tokens']; t['sus_sec'] += w['sec']
for t in thr.values():
    t['tok_s_overall'] = t['tokens'] / t['wall'] if t['wall'] else None; t['tok_s_sustained_90live'] = t['sus_tok'] / t['sus_sec'] if t['sus_sec'] else None
out['throughput'] = thr
json.dump(out, open(f'{od}/score187s2f.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('missing',)}, indent=1))

"""dev185.py OUTDIR dev_*.jsonl: headroom dev verdict. br185 rows -> run170-format rows -> E-0169 score169 (math: finalize87 path; zebra: tasks99,
capped = wrong) -> paired by item (EE vs HXR0): accuracy, cap rate, finished-wrong rate, EE - HX with item-bootstrap 95 % CIs, per task and pooled.
acc = 1 - cap - finished_wrong, so d_acc = -d_cap - d_finished_wrong."""
import sys, json, os, subprocess, numpy as np
from transformers import AutoTokenizer
od = sys.argv[1]; files = sys.argv[2:]; os.makedirs(od, exist_ok=True)
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
IM_END = 248046
rows = [json.loads(l) for f in files for l in open(f) if l.strip()]
by = {}
for r in rows:
    m = r['meta'] if isinstance(r['meta'], dict) else eval(r['meta']); g = r['gen']; stop = bool(r['stopped'])
    o = dict(model='hybrid', bench=m['task'], task=m['task'], arm=m['arm'], seed=r['seed'], id=m['item'], idx=m['idx'], gold=m['gold'], gen_ids=g,
             hit_cap=not stop, prompt_len=len(r['prompt_ids']), n_tokens=len(g), n_gen=len(g), text=tok.decode(g, skip_special_tokens=False))
    by.setdefault((m['arm'], m['task']), []).append(o)
sc = {}
for (arm, task), L in by.items():
    fn = f'{od}/rows_{arm}_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); pu = f'{od}/pu_{arm}_{task}.jsonl'
    subprocess.run([sys.executable, '/SSD/actquant_rloop/E-0169/p3/score169.py', fn, '--task', task, '--out', pu], check=True)
    for l in open(pu):
        u = json.loads(l); sc[(arm, task, u['id'])] = (u['value'], u['hit_cap'])
rng = np.random.default_rng(0)
def ci(d):
    d = np.asarray(d, float); b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1); return dict(m=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(d))
out = {}
for task in ('math', 'zebra', 'all'):
    ids = sorted({k[2] for k in sc if k[0] == 'HXR0' and (task == 'all' or k[1] == task)} & {k[2] for k in sc if k[0] == 'EE' and (task == 'all' or k[1] == task)})
    def get(arm):
        v = [sc[next(k for k in sc if k[0] == arm and k[2] == i)] for i in ids]
        acc = np.array([x[0] for x in v]); cap = np.array([float(x[1]) for x in v]); fw = 1 - acc - cap
        return acc, cap, fw
    h, e = get('HXR0'), get('EE')
    out[task] = dict(n=len(ids), HX=dict(acc=float(h[0].mean()), cap=float(h[1].mean()), finished_wrong=float(h[2].mean())),
                     EE=dict(acc=float(e[0].mean()), cap=float(e[1].mean()), finished_wrong=float(e[2].mean())),
                     d_acc=ci(e[0] - h[0]), d_cap=ci(e[1] - h[1]), d_finished_wrong=ci(e[2] - h[2]),
                     discordant=dict(EE_only=int(((e[0] > h[0])).sum()), HX_only=int((h[0] > e[0]).sum())))
json.dump(out, open(f'{od}/dev_verdict.json', 'w'), indent=1); print(json.dumps(out, indent=1))

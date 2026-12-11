"""E-0098 exec_6 probe (report only; no E-0098 row uses it): flash-linear-attention / causal-conv1d against transformers' reference PyTorch GDN ops on 2 calib48 traces.
usage: fla98.py run <out.pt> | fla98.py compare <ref.pt> <fla.pt>"""
import contextlib, json, os, sys, time
import torch
if sys.argv[1] == 'compare':
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    out = dict(ref={k: a[k] for k in ('libs', 'ms', 'warn')}, fla={k: b[k] for k in ('libs', 'ms', 'warn')}, traces={})
    for path in ('chunk', 'decode'):
        for i in a[path]:
            d = (a[path][i] - b[path][i]).abs(); out['traces'][f'{path} {i}'] = dict(n=len(d), max_abs_dlogp=float(d.max()), mean_abs_dlogp=float(d.mean()), bitwise=bool(torch.equal(a[path][i], b[path][i])))
    print(json.dumps(out, indent=1)); sys.exit()
import hyb93b as H, score98 as S8, gen98 as G, lib97
model, tok, rt, wck = lib97.load()
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl')]; its = {x['id']: x for x in json.load(open(os.environ['E97'] + '/results/items/calib48.json'))}
TR = []
for r in rows:
    pid = tok(tok.apply_chat_template([{'role': 'user', 'content': its[r['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    if len(r['gen_ids']) >= 600: TR.append(dict(id=r['id'], L=len(pid), ids=pid + r['gen_ids'][:600]))
    if len(TR) == 2: break
gdn = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]; T = dict(t=0.0, n=0, t0=0.0)
def pre(m, a): torch.cuda.synchronize(); T['t0'] = time.time()
def post(m, a, o): torch.cuda.synchronize(); T['t'] += time.time() - T['t0']; T['n'] += 1
for m in gdn: m.register_forward_pre_hook(pre); m.register_forward_hook(post)
res = dict(chunk={}, decode={}, ms={})
with torch.no_grad(), rt.context():
    for t in TR: res['chunk'][t['id']] = S8.lp_pass_cfg(model, t['ids'], t['L'], {}).cpu()     # first pass: warm-up + values
    T.update(t=0.0, n=0)
    for t in TR: S8.lp_pass_cfg(model, t['ids'], t['L'], {})
    res['ms']['chunk_per_layer_per_trace'] = 1e3 * T['t'] / T['n']
    eng = G.FakeEngine(model, None)
    items = [dict(ids=t['ids'][:t['L']], cap=600, key=t['id'], tgt=t['ids'][t['L']:], lp=[]) for t in TR]
    def choose(lg, it, n):
        j = it['tgt'][n]; it['lp'].append(float(torch.log_softmax(lg.double(), -1)[j])); return j
    T.update(t=0.0, n=0); t0 = time.time(); eng.run(items, 2, 2560, choose); wall = time.time() - t0
    res['ms']['decode_gdn_module_per_layer_step_B32'] = 1e3 * T['t'] / T['n']; res['ms']['decode_whole_step_B32'] = 1e3 * wall / 599
    res['decode'] = {it['key']: torch.tensor(it['lp'], dtype=torch.float64) for it in items}
import importlib.metadata as md
res['libs'] = {n: (md.version(n) if any(d.metadata['Name'] == n for d in md.distributions()) else None) for n in ('flash-linear-attention', 'causal-conv1d', 'torch', 'transformers')}
res['warn'] = None
torch.save(res, sys.argv[2]); print(res['libs'], res['ms'], flush=True)

"""E-0125 p1 analysis (login node; json + numpy): tok/s (new fq path vs old path E-0118 pilot2 / PK), JSD on 64 p6 traces (new vs old, vs the A0
teacher; paired per trace), accuracy (S20@128, S30@160, 3 seeds, new vs E-0118 pilot2 old rows; paired per item).
  python3 ana125.py  -> results/ana125.json, results/ana125.md"""
import json, os, glob, math
import numpy as np
X = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'; R = f'{X}/E-0125/results'; G = f'{R}/gs15'; E118 = f'{X}/E-0118/results/gs15'
out = {}; md = []
def tl(fn): return [json.loads(l) for l in open(fn)]
# ---------------------------------------------------------------- tok/s
tok = {}
for fn in sorted(glob.glob(f'{G}/fq/tok/timing_*.jsonl') + glob.glob(f'{G}/fq/acc/timing_*.jsonl')):
    for r in tl(fn): tok[r['arm']] = dict(sec=r['sec'], gen=r['gen_tokens'], tps=r['gen_tokens'] / r['sec'], finished=r['finished'], n=r['n'], fq=r.get('fq_cfg'))
old = json.load(open(f'{R}/old_timing.json')) if os.path.exists(f'{R}/old_timing.json') else {}
out['tok'] = dict(new=tok, old=old)
md.append('| run | sec | gen tokens | tok/s |'); md.append('|---|---:|---:|---:|')
for k, v in list(tok.items()) + list(old.items()): md.append(f"| {k} | {v['sec']:.0f} | {v['gen']:,} | {v['tps']:,.0f} |")
# ---------------------------------------------------------------- JSD
def jl(name):
    p = f'{G}/jsd/{name}'
    if not os.path.exists(p + '.npz'): return None
    z = np.load(p + '.npz'); j = json.load(open(p + '.json')); return z, j
jsd = {}
for kv, cell in (('PK', 'S20_m128'), ('K3', 'S20_m128'), ('PK', 'S30_m160')):
    a, b = jl(f'fq_{kv}_{cell}'), jl(f'old_{kv}_{cell}')
    if not (a and b): continue
    base = a[1]['base']; assert base == b[1]['base']
    n = len(base) - 1; seq = lambda z: np.array([z['jsd'][base[i]:base[i + 1]].mean() for i in range(n)])
    sa, sb = seq(a[0]), seq(b[0]); d = sa - sb
    pos = np.concatenate([np.arange(base[i + 1] - base[i]) for i in range(n)])
    bins = {}
    for lo, hi in ((0, 512), (512, 2048), (2048, 8192), (8192, 10 ** 9)):
        m = (pos >= lo) & (pos < hi)
        if m.any(): bins[f'{lo}-{hi if hi < 10 ** 9 else "end"}'] = dict(new=float(a[0]['jsd'][m].mean()), old=float(b[0]['jsd'][m].mean()))
    jsd[f'{kv}-{cell.replace("_m", "@")}'] = dict(new_mean=float(a[0]['jsd'].mean()), old_mean=float(b[0]['jsd'].mean()), new_top1=float(a[0]['top1'].mean()), old_top1=float(b[0]['top1'].mean()),
                                new_nll=float(a[0]['nll'].mean()), old_nll=float(b[0]['nll'].mean()), paired_seq_diff=float(d.mean()), paired_seq_se=float(d.std(ddof=1) / math.sqrt(n)),
                                n_traces=n, positions=int(base[-1]), seq_rho=float(np.corrcoef(sa, sb)[0, 1]), bins=bins,
                                new_sec=a[1]['info']['sec'], old_sec=b[1]['info']['sec'], new_mism=a[1]['info']['n_token_mismatch'], old_mism=b[1]['info']['n_token_mismatch'])
    ref = f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0118/p6/gs15/cells/S20_m128.npz'
    if kv == 'PK' and cell == 'S20_m128' and os.path.exists(ref):
        rz = np.load(ref); rs = np.array([rz['jsd'][base[i]:base[i + 1]].mean() for i in range(n)]); d2 = sb - rs
        jsd['PK-S20@128']['old120_first64_mean'] = float(rz['jsd'][:base[-1]].mean())
        jsd['PK-S20@128']['old64_minus_old120_seq_diff'] = float(d2.mean()); jsd['PK-S20@128']['old64_minus_old120_seq_se'] = float(d2.std(ddof=1) / math.sqrt(n))
out['jsd'] = jsd
# ---------------------------------------------------------------- accuracy
def pu(files):
    v = {}
    for fn in files:
        for r in tl(fn):
            if r.get('preempted'): continue
            v.setdefault(r['id'], {})[r['k']] = r['value']
    return v
oldpu = tl(f'{E118}/pilot2/per_unit.jsonl')
acc = {}
for cell, arm_old, M in (('S20@128', 'S20_S20m128k', 128), ('S30@160', 'S30_S30m160k', 160)):
    tag = 'PK-S20-m128' if M == 128 else 'PK-S30-m160'
    nf = sorted(glob.glob(f'{G}/fq/tok/{tag}-fq_pu.jsonl') + glob.glob(f'{G}/fq/acc/{tag}k*-fq_pu.jsonl'))
    if not nf: continue
    new = pu(nf); o = {}
    for r in oldpu:
        if r['arm'].startswith(arm_old) and r['M'] == M * 10 ** 6: o.setdefault(r['id'], {})[r['k']] = r['value']
    for i, kv_ in pu(sorted(glob.glob(f'{G}/old/acc/{tag}k*-old_pu.jsonl'))).items(): o.setdefault(i, {}).update(kv_)   # E-0125 old-path extra seeds
    ks = sorted(set.intersection(*[set(new[i]) & set(o.get(i, {})) for i in new]))
    ids = sorted(i for i in o if i in new and all(k in new[i] and k in o[i] for k in ks))
    a_ = np.array([np.mean([new[i][k] for k in ks]) for i in ids]); b_ = np.array([np.mean([o[i][k] for k in ks]) for i in ids]); d = a_ - b_
    per_k = {k: dict(new=100 * float(np.mean([new[i][k] for i in ids])), old=100 * float(np.mean([o[i][k] for i in ids]))) for k in ks}
    acc[cell] = dict(n_items=len(ids), seeds=ks, new=100 * float(a_.mean()), old=100 * float(b_.mean()), diff=100 * float(d.mean()), paired_se=100 * float(d.std(ddof=1) / math.sqrt(len(ids))),
                     per_seed=per_k, files_new=[os.path.basename(f) for f in nf])
out['acc'] = acc
dv = f'{G}/div125.json'
if os.path.exists(dv): out['div'] = {k: {kk: vv for kk, vv in v.items() if kk != 'first_div'} for k, v in json.load(open(dv)).items()}
json.dump(out, open(f'{R}/ana125.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items()}, indent=1)[:6000])

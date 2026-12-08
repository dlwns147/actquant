"""E-0036 analysis: freeze joint and simple per-layer (bits, depth) choices on docs 0-7 under the per-layer byte cap
(3-bit, depth-0 K bytes), score on docs 8-15 with the final mask on and off; sanity (a)-(c); bootstrap; figures.
    python3 code/analyze.py --npz <probe npz> --res results"""
import argparse, json, os, shutil
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--npz', required=True); ap.add_argument('--res', default='results'); ap.add_argument('--n_fit', type=int, default=8)
a = ap.parse_args(); R = a.res; os.makedirs(f'{R}/raw', exist_ok=True); os.makedirs(f'{R}/figures', exist_ok=True)
shutil.copy(a.npz, f'{R}/raw/' + os.path.basename(a.npz))
z = np.load(a.npz); E = z['err']; S = z['sig']; BY = z['bytes']; CAP = float(z['cap']); BITS = list(z['bits']); DEP = list(z['depths']); LAY = list(z['layers'])
E = E[:, LAY]; S = S[:, LAY]; nD, nL = E.shape[:2]; FIT, TEST = list(range(a.n_fit)), list(range(a.n_fit, nD))
feas = BY <= CAP + 1e-6; ON, OFF = 0, 1; i4 = BITS.index(4)
def choose(f):
    Ef = E[FIT].sum(0)                                   # (L, B, D, 2)
    joint, simple = [], []
    for l in range(nL):
        c = np.where(feas, Ef[l, :, :, f], np.inf); joint.append(np.unravel_index(np.argmin(c), c.shape))
        j = int(np.argmin(Ef[l, i4, :, f])); cb = np.where(feas[:, j], Ef[l, :, j, f], np.inf); simple.append((int(np.argmin(cb)), j))
    return joint, simple
def score(ch, f, docs):
    return np.array([sum(E[d, l, ch[l][0], ch[l][1], f] for l in range(nL)) for d in docs])
rng = np.random.default_rng(0); B = 1000
def boot(ej, es):
    idx = rng.integers(0, len(ej), (B, len(ej)))
    mean_g = (1 - ej[idx] / es[idx]).mean(1); pool_g = 1 - ej[idx].sum(1) / es[idx].sum(1)
    return [float(np.percentile(mean_g, 2.5)), float(np.percentile(mean_g, 97.5))], [float(np.percentile(pool_g, 2.5)), float(np.percentile(pool_g, 97.5))]
out = {'cap_bytes_per_layer': CAP, 'bytes_per_layer': {f'{b}b': dict(zip(map(str, DEP), map(float, BY[i]))) for i, b in enumerate(BITS)},
       'feasible': {f'{b}b': [int(d) for d, ok in zip(DEP, feas[i]) if ok] for i, b in enumerate(BITS)}, 'n_fit_docs': len(FIT), 'n_test_docs': len(TEST), 'n_layers': nL}
per_unit, metrics = [], {}
jo, si = choose(ON)
out['choices_fit_mask_on'] = {'joint': [[int(BITS[i]), int(DEP[j])] for i, j in jo], 'simple': [[int(BITS[i]), int(DEP[j])] for i, j in si]}
for name, f in [('mask_on', ON), ('mask_off', OFF)]:
    ej, es = score(jo, f, TEST), score(si, f, TEST); g = 1 - ej / es; ci_m, ci_p = boot(ej, es)
    out[f'joint_gain_{name}'] = dict(mean_over_docs=float(g.mean()), pooled_ratio=float(1 - ej.sum() / es.sum()), per_doc=g.tolist(), boot95_mean=ci_m, boot95_pooled=ci_p,
                                    err_joint=ej.tolist(), err_simple=es.tolist())
    metrics[f'joint_gain_{name}'] = {'joint_vs_simple': g.tolist()}
    per_unit += [{'metric': f'joint_gain_{name}', 'group': 'joint_vs_simple', 'unit': f'doc-{d}', 'value': float(v)} for d, v in zip(TEST, g)]
# secondary: choices refit on mask-off calibration, scored mask off
jo2, si2 = choose(OFF); ej, es = score(jo2, OFF, TEST), score(si2, OFF, TEST)
out['secondary_refit_mask_off'] = dict(mean_over_docs=float((1 - ej / es).mean()), pooled_ratio=float(1 - ej.sum() / es.sum()),
                                       joint=[[int(BITS[i]), int(DEP[j])] for i, j in jo2], simple=[[int(BITS[i]), int(DEP[j])] for i, j in si2])
# secondary: strict-layer counts (depth fitted on docs 0-7 with mask on, gains on docs 8-15)
Ef, Et = E[FIT].sum(0), E[TEST].sum(0); lg = {}
for b in (2, 3, 4):
    i = BITS.index(b); jf = np.argmin(Ef[:, i, :, ON], 1)
    lg[b] = (1 - Et[np.arange(nL), i, jf, ON] / Et[:, i, 0, ON], 1 - Et[np.arange(nL), i, jf, OFF] / Et[:, i, 0, OFF], jf)
out['strict_layers'] = {f'{b}b': dict(n_gain_on_ge10_off_lt5=int(((lg[b][0] >= .10) & (lg[b][1] < .05)).sum()), n_gain_on_ge10=int((lg[b][0] >= .10).sum()),
                                      gain_on=lg[b][0].round(4).tolist(), gain_off=lg[b][1].round(4).tolist(), depth=[int(DEP[j]) for j in lg[b][2]]) for b in (2, 3, 4)}
out['strict_layers']['strict_count'] = int(((lg[2][0] >= .10) & (lg[4][0] <= 0) & (lg[2][1] < .05)).sum())
# sanity
sa = z['sanity_fp_p0_err'][:, LAY]; pl = z['plant'][:, LAY]
ca = float(np.nanmax(np.abs(pl[..., 1] - pl[..., 0]) / pl[..., 0])); cb = float(np.nanmin(np.abs(pl[..., 3] - pl[..., 2]) / pl[..., 2]))
pk = z['parity_keys']; pm, kx, orr = z['parity_mask_match'], z['parity_key_maxabs'], z['parity_out_relerr']
out['sanity'] = {'a_max_err_over_sig_16bit_p0': float(np.nanmax(sa)), 'a_pass': bool(np.nanmax(sa) <= 1e-6),
                 'b_rows': [dict(bits=int(k[0]), depth=int(k[1]), layer=int(k[2]), step=int(k[3]), mask_match=bool(m_), key_maxabs=float(x), out_relerr=float(o), val_maxabs=float(v), attn_in_relerr=float(ai))
                            for k, m_, x, o, v, ai in zip(pk, pm, kx, orr, z['parity_val_maxabs'], z['parity_attn_in_relerr'])],
                 'b_pass': bool(len(pk) > 0 and pm.all() and (kx <= 1e-3).all() and (orr <= 1e-3).all()),
                 'c_max_rel_change_mask_on': ca, 'c_min_rel_change_mask_off': cb, 'c_pass': bool(ca <= 1e-6 and cb > 1e-3)}
out['sanity_all_pass'] = out['sanity']['a_pass'] and out['sanity']['b_pass'] and out['sanity']['c_pass']
json.dump(out, open(f'{R}/summary.json', 'w'), indent=1); json.dump(metrics, open(f'{R}/metrics.json', 'w'), indent=1)
open(f'{R}/per_unit.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in per_unit))
# per (doc, layer, bits, depth, mask) raw table
with open(f'{R}/raw/err_table.csv', 'w') as fh:
    fh.write('doc,layer,kbits,depth,final_mask,err,sig,bytes\n')
    for d in range(nD):
        for li, l in enumerate(LAY):
            for i, b in enumerate(BITS):
                for j, p in enumerate(DEP):
                    for f, fm in ((ON, 'on'), (OFF, 'off')): fh.write(f'{d},{l},{b},{p},{fm},{E[d, li, i, j, f]:.6g},{S[d, li]:.6g},{BY[i, j]:.1f}\n')
# figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
for k, (nm, ch) in enumerate([('joint', jo), ('simple', si)]):
    ax[0].plot(LAY, [BITS[i] if BITS[i] < 16 else 5 for i, _ in ch], 'o-' if k == 0 else 's--', label=nm, alpha=.8)
    ax[1].plot(LAY, [DEP[j] for _, j in ch], 'o-' if k == 0 else 's--', label=nm, alpha=.8)
ax[0].set_ylabel('key bits'); ax[1].set_ylabel('prune depth (channels of 128)'); ax[1].set_xlabel('layer'); ax[0].legend(); ax[0].set_title('Frozen per-layer choices (docs 0-7, final mask on, same byte cap)')
fig.tight_layout(); fig.savefig(f'{R}/figures/choices.png', dpi=90); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 4)); x = np.arange(len(TEST))
ax.bar(x - .2, out['joint_gain_mask_on']['per_doc'], .4, label='final mask on'); ax.bar(x + .2, out['joint_gain_mask_off']['per_doc'], .4, label='final mask off')
for t, c in ((.10, 'g'), (.03, 'r'), (.05, 'k')): ax.axhline(t, color=c, ls=':', lw=1)
ax.set_xticks(x); ax.set_xticklabels([str(d) for d in TEST]); ax.set_xlabel('held-out document'); ax.set_ylabel('joint gain = 1 - err_joint / err_simple'); ax.legend()
ax.set_title('Held-out attention-output error reduction'); fig.tight_layout(); fig.savefig(f'{R}/figures/gain_per_doc.png', dpi=90); plt.close(fig)
import yaml
yaml.safe_dump([dict(file='figures/choices.png', title='Per-layer key bits and prune depth: joint vs simple', claim='C-0123',
                     caption='Choices frozen on documents 0-7 with the final mask on, each under the per-layer cap (bytes of 3-bit, depth 0). 16-bit drawn at 5.',
                     how_to_read='Where the two lines differ, the joint choice picks a different bits/depth pair than the depth-from-4-bit policy.'),
                dict(file='figures/gain_per_doc.png', title='Joint gain per held-out document, final mask on vs off', claim='C-0123',
                     caption='Gain = 1 - summed (36 layers) post-o_proj error of the joint choice / that of the simple choice; documents 8-15, one run.',
                     how_to_read='Green dotted = 10% win threshold, red = 3% kill threshold (mask on); black = 5% mask-off threshold.')],
               open(f'{R}/figures.yaml', 'w'), sort_keys=False)
print(json.dumps({k: out[k] for k in ('joint_gain_mask_on', 'joint_gain_mask_off')}, indent=0)[:1500]); print('sanity', out['sanity_all_pass'], {k: v for k, v in out['sanity'].items() if k != 'b_rows'})

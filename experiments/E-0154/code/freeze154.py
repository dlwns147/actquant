"""E-0154 step 4 (gs15 container): collect every score per plan and stream into results/p1_scores_frozen.json (+ .sha256). Reads NO accuracy.
scores per (plan, stream): C_w (token-local g), C (unweighted ||delta||^2), C_w^full (full-sequence g), each = mean over tokens of the sum over the 24 GDN layers; per layer mean and per-128-token block mean also stored.
per plan: Eq. 8 2K (E-0153 p1_scores.json = E-0128 p52 calib152.pt table), Eq. 8 16K per stream (calib154 table: sum over the 768 heads of cost[head, width]), long-memory width rule (E-0153), n 2-bit.
usage: python freeze154.py <nstreams> <out.json>"""
import json, sys, hashlib, os, numpy as np, torch
ns = int(sys.argv[1]); R = '/SSD/actquant_rloop/E-0154'
lock = json.load(open(f'{R}/p3_lock.json')); rule = json.load(open(f'{R}/p4_rule.json')); res = json.load(open(f'{R}/plans_resolved.json'))
p1 = json.load(open(f'{R}/p1_scores.json'))['plans']
out = dict(note='frozen before any accuracy is read; lower = better for every cost; per stream = one WikiText-2 stream of 16,384 scored tokens', plans={}, streams=ns,
           rule_sha256=rule['sha256_of_body_without_this_field'], lock_sha256=lock['sha256_of_body_without_this_field'])
for pid in rule['plans']:
    P = lock['plans'][pid]; nm = P['name']; bits = np.array(P['bits'])
    d = dict(name=nm, eq8_2k=p1[pid]['eq8_2k'], logmem_width=p1[pid]['logmem_width'], n2bit=p1[pid]['n2bit'], eq8_worst=p1[pid]['eq8_worst'], streams={})
    assert d['name'] == p1[pid]['name']
    for k in range(ns):
        f = f'{R}/out/main_s{k}/{nm}_pert-1.npz'; z = np.load(f); s = {}
        for key in ('cw', 'cu', 'cf'):
            a = z[key].astype(np.float64); s[key] = float(a.sum(0).mean()); s[key + '_layer'] = a.mean(1).tolist(); s[key + '_block128'] = a.sum(0).reshape(-1, 128).mean(1).tolist()
            s[key + '_top2tok_share'] = float(np.sort(a.sum(0))[::-1][:2].sum() / a.sum())
        tab = torch.load(f'{R}/out/g/eq8_16k_s{k}.pt', weights_only=False); W = list(tab['widths']); c = tab['cost'].numpy().astype(np.float64)
        s['eq8_16k'] = float(c[np.arange(768), [W.index(int(b)) for b in bits]].sum()); d['streams'][str(k)] = s
    out['plans'][pid] = d
json.dump(out, open(sys.argv[2], 'w'), indent=1); h = hashlib.sha256(open(sys.argv[2], 'rb').read()).hexdigest(); open(sys.argv[2] + '.sha256', 'w').write(h + '\n'); print('frozen', sys.argv[2], h)

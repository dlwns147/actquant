"""E-0165 p2 step 4/5: whole-plan replay (E-0155 distance = mean JSD vs the fp32-state teacher, K3 on, every 5th position) of the panel on the 12 traces; replay pick on the 6 discovery traces from the menu (no C_h pair), then untouched-trace paired differences.
usage: wpana165.py <cells_root> <frozen.json> <manifest.json> <out.json>"""
import sys, glob, re, os, json, hashlib, numpy as np
root, frf, manf, outf = sys.argv[1:5]
fr = json.load(open(frf)); man = json.load(open(manf))
C = {}
for f in glob.glob(root + '/**/PLAN_*_m1000_s16.npz', recursive=True):
    t = re.match(r'PLAN_(\w+?)_m1000_s16', os.path.basename(f)).group(1); z = np.load(f); C[t] = dict(jsd=z['jsd'], nll=z['nll'], lens=z['lens'], sub=int(z['sub']), ids=list(z['ids']))
print('cells', sorted(C))
def pt(x, L, sub):
    r = []
    for i in range(len(L)):
        t = np.arange(0, L[i]); t = t[t % sub == 0]; r.append(x[i, t].mean())
    return np.array(r)
R = C['F32']; ids = R['ids']; assert len(ids) == 12
dist = {t: pt(P['jsd'], P['lens'], P['sub']) for t, P in C.items()}; nllc = {t: pt(P['nll'], P['lens'], P['sub']) - pt(R['nll'], R['lens'], R['sub']) for t, P in C.items()}
for t, P in C.items(): assert list(P['ids']) == list(ids)
DISC, TEST = list(range(6)), list(range(6, 12)); tc = 2.015
menu = ['M%d_%d_%d' % tuple(p) for p in fr['replay_menu']]
out = dict(trace_ids=[str(x) for x in ids], F32_self_distance_max=float(np.abs(R['jsd']).max()))
out['menu_disc_distance'] = {t: float(dist[t][DISC].mean()) for t in menu}; out['base_disc_distance'] = float(dist['HX1017'][DISC].mean())
pick = min(menu, key=lambda t: dist[t][DISC].mean()); out['replay_pick'] = pick; out['replay_pick_pair'] = man[pick]['pair']
out['menu_ranked_disc'] = sorted(menu, key=lambda t: dist[t][DISC].mean())
chp = 'CH%d_%d_%d' % tuple(fr['ch_opposing_pair']['pair']) if fr['ch_opposing_pair'] else None
out['replay_pick_equals_ch_pair'] = bool(chp and man[pick]['pair'] == man[chp]['pair'])
def pdiff(tag, idx):
    d = dist['HX1017'][idx] - dist[tag][idx]; n = len(idx); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); t = tc if n == 6 else 2.353
    dn = nllc['HX1017'][idx] - nllc[tag][idx]; mn = dn.mean(); sn = dn.std(ddof=1) / np.sqrt(n)
    return dict(dist_gain_mean=float(m), lower95=float(m - t * se), upper95=float(m + t * se), per_trace=[float(x) for x in d], nll_gain_mean=float(mn), nll_lower95=float(mn - t * sn), nll_upper95=float(mn + t * sn), base_distance_mean=float(dist['HX1017'][idx].mean()))
panel = [t for t in C if t not in ('F32', 'HX1017')]
out['panel_discovery'] = {t: pdiff(t, DISC) for t in panel}; out['panel_untouched'] = {t: pdiff(t, TEST) for t in panel}
out['base_vs_F32'] = dict(base_dist_disc=float(dist['HX1017'][DISC].mean()), base_dist_untouched=float(dist['HX1017'][TEST].mean()))
s = json.dumps(out, indent=1, sort_keys=True); open(outf, 'w').write(s); print(s[:3000]); print(hashlib.sha256(s.encode()).hexdigest())

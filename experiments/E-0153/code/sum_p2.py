"""E-0153 p2 summary of results/p2_pairs.csv -> results/p2_summary.txt"""
import pandas as pd, numpy as np, sys
d = pd.read_csv('results/p2_pairs.csv'); out = []
P = lambda *a: (print(*a), out.append(' '.join(str(x) for x in a)))
d['zacc'] = d.acc_re / d.acc_re_se; d['zcap'] = d.cap_re / d.cap_re_se; d['zW'] = d.W_re / d.W_re_se
d['zhr'] = d.loghr / d.loghr_se; d['zrm'] = d.rmst / d.rmst_se; d['zacc_i'] = d.acc / d.acc_se; d['zcap_i'] = d.cap / d.cap_se
# orient: A better in accuracy
flip = d.acc_re < 0
for c in ['acc', 'cap', 'W', 'acc_re', 'cap_re', 'W_re', 'loghr', 'rmst', 'zacc', 'zcap', 'zW', 'zhr', 'zrm', 'zacc_i', 'zcap_i']: d.loc[flip, c] = -d.loc[flip, c]
d['share'] = d.cap / d.acc; d['dec'] = d.zacc.abs() > 2
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
for kind in d.kind.unique():
    for ct in d[d.kind == kind].contest.unique():
        s = d[(d.kind == kind) & (d.contest == ct)]; dc = s[s.dec]
        P(f'\n== {kind} / {ct}: pairs {len(s)}, decisive (|z_acc,RE|>2) {len(dc)}')
        if len(dc) == 0: continue
        sh = dc.share
        P(f'  acc gap median {dc.acc.median():.2f} (A better); cap gap median {dc.cap.median():.2f}; W gap median {dc.W.median():.2f}; mean W {dc.W.mean():.2f}')
        P(f'  pooled share sum(cap)/sum(acc) = {dc.cap.sum() / dc.acc.sum():.3f}; per-pair share median {sh.median():.2f} IQR {sh.quantile(.25):.2f}-{sh.quantile(.75):.2f}; share>=0.8: {(sh >= .8).sum()}/{len(dc)}; share>=1.0: {(sh>=1).sum()}')
        P(f'  |W|<=2 pts: {(dc.W.abs() <= 2).sum()}/{len(dc)}; |zW|<=2: {(dc.zW.abs() <= 2).sum()}/{len(dc)}; W carries >=half (share<=.5): {(sh <= .5).sum()}/{len(dc)}; both prediction conditions: {((sh >= .8) & (dc.W.abs() <= 2)).sum()}/{len(dc)}')
        big = dc[dc.acc >= 4]; 
        if len(big): P(f'  gaps >=4 pts: n={len(big)} share median {big.share.median():.2f}, >=0.8: {(big.share >= .8).sum()}, |W|<=2: {(big.W.abs() <= 2).sum()}')
        P(f'  tau (job SD, pts): acc {dc.acc_tau.median():.2f} cap {dc.cap_tau.median():.2f} W {dc.W_tau.median():.2f}  | SE_re acc {dc.acc_re_se.median():.2f} cap {dc.cap_re_se.median():.2f} W {dc.W_re_se.median():.2f}')
        P(f'  median |z|: acc {dc.zacc.abs().median():.2f} cap {dc.zcap.abs().median():.2f} loghr {dc.zhr.abs().median():.2f} rmst {dc.zrm.abs().median():.2f} W {dc.zW.abs().median():.2f}')
        P(f'  sign agreement with acc: cap {(dc.cap > 0).mean():.2f} loghr {(dc.loghr > 0).mean():.2f} rmst {(dc.rmst > 0).mean():.2f}  | |z|>2: acc {(dc.zacc.abs() > 2).sum()} cap {(dc.zcap.abs() > 2).sum()} hr {(dc.zhr.abs() > 2).sum()} rmst {(dc.zrm.abs() > 2).sum()}')
    # all pairs detection
    s = d[d.kind == kind]
    P(f'  [all {len(s)} pairs] |z|>2 counts: acc_re {(s.zacc.abs() > 2).sum()} acc_item {(s.zacc_i.abs() > 2).sum()} cap_item {(s.zcap_i.abs() > 2).sum()} hr {(s.zhr.abs() > 2).sum()} rmst {(s.zrm.abs() > 2).sum()}; median |z| acc {s.zacc_i.abs().median():.2f} cap {s.zcap_i.abs().median():.2f} hr {s.zhr.abs().median():.2f} rmst {s.zrm.abs().median():.2f}')
open('results/p2_summary.txt', 'w').write('\n'.join(out) + '\n'); d.to_csv('results/p2_pairs_oriented.csv', index=False)

# 11-27 (zero GPU): does the plain-J archive hold near-best-J configs as attention-heavy as the knapsack pick at each budget (memory within 1 % below b)?
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('U = {}')])
U = {}
for e in A: U.setdefault(key(e[0]), e)
A = list(U.values()); J = np.log([float(e[1]) for e in A]); Mm = np.array([mem(e[0]) for e in A]); P = np.array([parts(e[0]) for e in A])
KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))}
for i, b in enumerate(B):
    ok = (Mm <= b) & (Mm > b * 0.99); jb = J[ok].min(); near = ok & (J <= jb + np.log(1.10))
    pk = parts(KN[2 * i + 1])
    print(f'{b}: {ok.sum()} archive configs within 1 % below b; {near.sum()} within 10 % of the best J; their attnW range {P[near, 0].min():.2f}-{P[near, 0].max():.2f} (knapsack {pk[0]:.2f}); mlpW {P[near, 1].min():.2f}-{P[near, 1].max():.2f} (knapsack {pk[1]:.2f}); configs with attnW >= knapsack and J within 10 %: {int((near & (P[:, 0] >= pk[0])).sum())}')

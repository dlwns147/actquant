"""mk322l.py (host): stored-path price of hy322l.py, Nemotron. pr322lA_i: the four FP32 texts of set A (own text, 8 draws, as fp322 / fx322); pr322lB_i: the eight texts of set B, two a run (the prices a queue would use)
FROZEN before output 12-31 05:5x (lead's bar; the round's choice may tighten it): own-text stored-path forecast 1/2 mean_draws (sum over the text)^2 / T, 2 bit, basis as it is, against FP32 closed-loop KL of the 40 heads of fp322: (a) of the 19 heads with measured >= 1e-6 at least 80 % within [.5, 2] AND median |log2 ratio| at most half of the present price's; (b) rank >= .94 (present .94, GGA .91). (a) fails = the first order is not what is missing"""
import json,sys
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';I=json.load(open('../info322_nemo4b.json'));R={};K=None
for i in range(4):
    J=json.load(open(S+f'pr322b_nemo4b_{i}.json'));R.update({r['rid']:r for r in J['rows']});K={k:v for k,v in J.items() if k!='rows'}
w=lambda n,t:json.dump(dict(K,rows=[R[x] for x in t]),open(S+n+'.json','x'))
for i in(1,3,5,7): w(f'pr322lA_{i}',[I['A'][i]])
for i in range(4): w(f'pr322lB_{i}',I['B'][2*i:2*i+2])
print(K,len(I['B']))

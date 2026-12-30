"""mk322k.py (host): p164 point 2, the price's own error (open loop, exact writes, prompt state not encoded) at x .25, .5, 1 on the eight failing heads of fp322, FP32, texts 1, 3, 5, 7
FROZEN 12-31 05:5x before output: per head, KL / a^2 over the four texts. (i) at a = .25 within [.5, 2] of the own-text forecast (grouped by text, 8 draws) for >= 6 of 8 heads: the first-order price is right for small errors, else the FORECAST itself is wrong (revisit it). (ii) if (i): KL / a^2 at 1 against .25 outside [.5, 2]: curvature / saturation is a cause. (iii) closed loop (fp322 s) / open fixed at a = 1 outside [.5, 2]: feedback of re-encoding, writes or prompt encoding is a cause."""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for i in(1,3,5,7):
    J=json.load(open(S+f'fp322_nemo4b_{i}b.json'));h=[a['state'][0][:2] for a in J['arms'] if a['name'][0]=='o'];assert len(h)==8
    J['arms']=[dict(name='exact')]+[dict(name=f'{n}|{l}|{k}',state=[[l,k,2]],al=a,open=1,fix=1) for l,k in h for n,a in(('fq',.25),('fh',.5),('f1',1.))];json.dump(J,open(S+f'fx322_nemo4b_{i}.json','x'))

"""mk256.py (host): step 256, IS THE KV THE CARRIER OF THE DAMAGE THAT STAYS? (c177, prior k78 GO / GO) The 40 whole texts of step 253, no labels. A 128-token stretch with heads at 2 bit, then 6 bit again; one token after its end a part of the row's memory is overwritten by the undisturbed row's (refill256.py)
19 rows a text: R; A20, A40, A60 (573 heads, at 20, 40, 60 % of the thinking), S60 (the 162 slow heads): each P = plain, K = KV made clean (error only in the state), S = state made clean (error only in the KV), and B = both clean for A20, A40, A60 (must be 0: gate); F60 (411 fast) P, K, S. Specs q179c50V_x1 .. x8; k256.sh. x0 = smoke: one text cut to about 1,400 tokens, 19 slots
READ (read256.py): KL(R || row) a token by lag after the stretch, thinking tokens only; late = lag 1,536 to 2,048; total = lag 2 to 2,048
FROZEN before any output, on A20, A40, A60 together (mean over a text's stretches, text bootstrap), GATE first: every B row exactly 0 from lag 2 on.
  g = 1 - late(K) / late(P) = share of the late damage that goes when the KV is made clean. KV IS THE CARRIER if g >= .5 with the lower end > .25; NOT if g <= .2; between: both carry
  WORTH A PRICE only if also total(S) / total(P) >= .2 (the KV's part of the whole damage), since the present price already holds the state's own part and, inside its 2,048-token replays, the KV's too: a separate term can only pay for what differs from head to head: share of S in P for the slow against the fast heads told beside
Forecast (lead): g = .55, total(S) / total(P) = .3; late(S) / late(P) = .7 (parts need not add to 1: a floor of about .002 comes with any disturbance)"""
import json,copy,numpy as np
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
def rows(d,cutto=None):
    T={}
    for r in d['rows']: T.setdefault(r['group'],{})[r['meta']['arm'][4:]]=r
    R=[]
    for q,t in T.items():
        for a,F in(('R','P'),('A20','PKSB'),('A40','PKSB'),('A60','PKSB'),('S60','PKS'),('F60','PKS')):
            for f in F: r=copy.deepcopy(t[a]);r['rid']=f'{q}_256{a}{f}#1';r['meta'].update(arm=f's256{a}{f}',by='step 256');(f!='P') and r['meta'].update(fix=f);R.append(r)
    assert len(R)==19*len(T);return R
for b in range(1,9):
    d=json.load(open(SP+f'w{b}.json'));R=rows(d);json.dump(dict({k:v for k,v in d.items() if k!='rows'},rows=R),open(SP+f'x{b}.json','w'));print(b,len(R))
    if b==1:
        g=R[0]['group'];S=[copy.deepcopy(r) for r in R if r['group']==g];p=len(S[0]['prompt_ids']);s0=-(-(p+1)//128)*128
        for r in S:
            m=r['meta'];A=[e for n,e in m['tab'] if 'v' in e and n!=p];r['n_end']=r['t_b']=1400;r['hist']=r['hist'][:1400];m['tab']=[[p,m['tab'][0][1]]]
            if A: m['st']=[s0+128,s0+256];m['tab']+=[[s0+128,A[0]],[s0+256,A[1]]]
            m['tab'].append([s0+1024,{'l':[['K',0,0,3]]}]);m['n1']=p+1400
        json.dump(dict({k:v for k,v in d.items() if k!='rows'},rows=S,mf=19),open(SP+'x0.json','w'));print('smoke',p,s0,len(S))

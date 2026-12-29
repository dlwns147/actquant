"""mk253.py (host): step 253, IS THE DAMAGE OF A 2-BIT STRETCH SET BY WHEN IT IS WRITTEN? (c176: four models and the lead: a write's price depends on the token at which it is made; X has one constant a head.) No labels, no answers graded: paired replay (refill235.py, heads may rise: go248.py) of the 40 whole puzzle texts of step 236b (calibration items, written with nothing lowered), 19 rows a text, specs q179c50V_w1 .. w8, k253.sh, cap off, KV 4 bit
Reference R: the 573 heads of set248 at 6 bit from the prompt's end on, the rest 8 bit; N = R again (floor). Every other row = R but for one stretch of 128 tokens in which heads are written at 2 bit, then 6 bit again:
 all 573: A20 A40 A60 A80 (that share of the thinking, to whole blocks), AE = last whole block before n1; B0 = [n1, n1 + 128), n1 = last multiple of 128 at or before </think> (holds the end of the thinking and the answer's first tokens); B1, B2, B3 = the next three blocks
 the 411 fast / 162 slow heads alone: F60 F0 F1 / S60 S0 S1
 L1 = 2 bit from the prompt's end to n1 (step 250's rule), L2 = to n1 + 128 (step 248's)
READ: KL(R || row) summed over the 512 tokens AFTER the stretch has ended (what a later rise does not repair), mean over texts, text bootstrap
FROZEN before any output: q = mean(B0, B1) / mean(A20, A40, A60, A80). The common cause (position of the write) SUPPORTED if q >= 3 with the lower end > 1.5; REFUTED as a price from the model's own law if q <= 1.5; between: open. Told beside: the same for the comma after the reasoning string (log p lost), fast against slow
Forecast (lead): q = 2 (KL counts open wording choices, of which the thinking has more); at the comma B0, B1 lose 10 x more than A20 .. A80; the fast heads carry over half"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';TE=248069
A=sorted(np.load(D+'E-0194/set248.npy').tolist());SL=sorted(set(A)&{int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162']});FA=sorted(set(A)-set(SL));assert (len(A),len(SL),len(FA))==(573,162,411)
for b in range(1,9):
    d=json.load(open(SP+f'n{b}.json'));T={};R=[];d['mf']=95
    for r in d['rows']:
        if r['meta']['ref']: T[r['group']]=r
    for q,r in T.items():
        p=len(r['prompt_ids']);k=r['hist'].index(TE)+1;n1=(p+k)//128*128;last=r['meta']['tab'][-1][0];s0=-(-(p+1)//128)*128;at=lambda f:s0+int(f*(n1-s0))//128*128
        P=dict(R=None,N=None,A20=(at(.2),A),A40=(at(.4),A),A60=(at(.6),A),A80=(at(.8),A),AE=(n1-128,A),B0=(n1,A),B1=(n1+128,A),B2=(n1+256,A),B3=(n1+384,A),F60=(at(.6),FA),F0=(n1,FA),F1=(n1+128,FA),S60=(at(.6),SL),S0=(n1,SL),S1=(n1+128,SL),L1=(p,n1),L2=(p,n1+128));assert len(P)==19
        for a,v in P.items():
            E={p:{'v':[[6,8,A]]}}
            if a[0]=='L': E={p:{'v':[[2,8,A]]},v[1]:{'v':[[6,8,A]]}};st=v
            elif v: E[v[0]]={'v':[[2,8,v[1]]]};E[v[0]+128]={'v':[[6,8,v[1]]]};st=(v[0],v[0]+128)
            else: st=(0,0)
            for n in list(E):
                if n>=last: del E[n]
            E.setdefault(last,{})['l']=[['K',0,0,3]]
            R.append(dict(r,rid=f'{q}_253{a}#1',meta=dict(r['meta'],tab=[[n,E[n]] for n in sorted(E)],arm='s253'+a,by='step 253',ref=int(a=='R'),st=list(st),n1=n1)))
    json.dump({**{k:v for k,v in d.items() if k!='rows'},'rows':R},open(SP+f'w{b}.json','w'));print(b,len(R),len(T),'answer tokens after n1',[len(r['prompt_ids'])+len(r['hist'])-(len(r['prompt_ids'])+r['hist'].index(TE)+1)//128*128 for r in T.values()])

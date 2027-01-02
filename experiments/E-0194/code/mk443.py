"""mk443.py [write] (host; step 443, round i60). FROZEN 2027-01-02 18:1x before output. IS ONE STATE WRITE RULE FOR ALL HEADS THE MISTAKE (contribution 2)? W1 = every write, W9 = once in 9, same bytes. Inside the method W9 - W1 = +3.7 counter lines at .60, -7.0 points on 8K maths + puzzles at .50
Cell: Qwen counters .60, 100 texts, 100 slots, one draw; Og (W1) and Of (W9) on file; table, KV, cap, seeds the same. Arms, heads under W9. 'Slowest 77' = step 430's slow tenth, where the stall was measured (gate decay alone, puzzles' saved texts, no answers; rank .98 with feat217.npz's decay + erase, 49 of 77 the same); the 98 and their controls by feat217.npz (calibration):
 Gs  all but the slowest 77 (Gemini: updates of slow heads stall under W9)          Gr  the slowest 77 only (its reverse)
 Ch  the 98 heads of step 225 (Codex: they keep the structure of an answer)         Cc  98 controls, matched inside each layer by least summed |log half life| difference
Reading (read443.py): right % of 720 lines, texts resampled, 95 %
 a split PASSES if arm - Og >= 1.9 with lower end > 0 AND arm - its opposite (Gs - Gr, Gr - Gs, Ch - Cc) has lower end > 0; DEAD if the upper end of arm - Og < 1.9 or of arm - opposite <= 0; else OPEN: one more draw, then parked
 Beside: lines both wrote; first line where the program is lost
THEN  a pass -> the same split on 8K maths + puzzles .50, 200 items x 4 draws, must not lose 3 points to Og; none -> W1 for all heads stays
Heads are chosen without any answer of these texts. Forecast (lead): Gs +2.5, Gr +0.5, Ch +1, Cc +0.5"""
import json,sys,numpy as np
from scipy.optimize import linear_sum_assignment as A
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';f=np.load(R+'E-0194/feat217.npz');h=f['half'].astype(float);o=np.argsort(h,kind='stable')
q=np.zeros(768,bool);q[o[384:576]]=1;C=np.where(q&(f['x']==3))[0];ga=sum(np.load(R+f'E-0194/b/rq430_{i}.jsonl.sg430.npz')['ga'].sum((0,2)) for i in range(8));dec=-ga[:,0]/ga[:,1];S=np.sort(np.argsort(dec)[:77]);assert len(C)==98;K=[]
for l in range(24):
    a=[i for i in C if i//32==l];b=[i for i in range(32*l,32*l+32) if i not in set(C)]
    if not a: continue
    assert len(b)>=len(a),(l,len(a));d=np.abs(np.log(h[a])[:,None]-np.log(h[b])[None]);i,j=A(d);K+=[b[x] for x in j]
K=np.array(sorted(K));assert len(K)==98 and not set(K)&set(C)
M=dict(Gs=sorted(set(range(768))-set(S.tolist())),Gr=S.tolist(),Ch=C.tolist(),Cc=K.tolist())
print('slowest 77: gate half life %.0f tokens and longer, layers'%(np.log(2)/dec[S].max()),np.bincount(S//32,minlength=24).tolist());print('98: half life %.0f to %.0f; controls %.0f to %.0f, medians %.1f %.1f; controls among the slowest 77: %d'%(h[C].min(),h[C].max(),h[K].min(),h[K].max(),np.median(h[C]),np.median(h[K]),len(set(K)&set(S))))
for a,w in M.items():
    D=json.load(open(f'{R}E-0191/specs/q179kr6Of.json'));assert len(D['rows'])==100
    for y in D['rows']: assert y['rid'].endswith('79kr6Of') and y['meta']['wr']=='fill';y['rid']=y['rid'][:-2]+a;y['meta'].update(wr='mix',wf=[int(x) for x in w],arm='d79kr6'+a,label='step443',by='step 443: heads once in 9: '+a)
    print(a,len(w),'heads once in 9;',D['rows'][0]['rid'])
    if 'write' in sys.argv: json.dump(D,open(f'{R}E-0191/specs/q179kr6{a}.json','x'))

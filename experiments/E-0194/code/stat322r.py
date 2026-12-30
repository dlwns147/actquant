"""stat322r.py (host): round i21 step 0, Claude's account (a) against (b): on answers on file (an322_*, gate322_h1r7): U's right rate on the rows P4 loses to full memory, J against P4 on rows both end, agreement, and right rate of Falcon-H1R by its own output length"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';ld=lambda p:[json.loads(l) for l in open(D+p)]
S={a:json.load(open(D+f'E-0194/b/an322_{a}.score.json')) for a in('U','J','G2','P4')};R={a:{q['id']:q for q in ld(f'E-0194/b/an322_{a}.jsonl')} for a in('J','G2','P4')}
K=list(S['J']);cut=[k for k in K if R['P4'][k]['reason']=='full'];m=lambda a,k:100*np.mean([S[a][i] for i in k])
print('rows P4 loses to full memory',len(cut),{a:round(m(a,cut),1) for a in S});o=[k for k in K if k not in set(cut)];print('the others',len(o),{a:round(m(a,o),1) for a in S})
b=[k for k in K if R['P4'][k]['ended'] and R['J'][k]['ended']];print('J and P4 both end',len(b),{a:round(m(a,b),1) for a in S},'same grade',round(100*np.mean([S['J'][k]==S['P4'][k] for k in b]),1))
x=[(a,b) for a in S for b in S if a<b];print('same grade, all rows',{a+'/'+b:round(100*np.mean([S[a][k]==S[b][k] for k in K]),1) for a,b in x})
n=np.array([len(R['P4'][k]['tokens']) for k in cut]);print('P4 cut at tokens',np.percentile(n,[0,25,50,75,100]))

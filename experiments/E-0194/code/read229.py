"""read229.py (host): step 229 (rule frozen in mk229.py). Whole given puzzle texts; loss and entropy change by phase: thinking after the cut | answer (after </think>) | KEY tokens = inside the quoted keys of the solution block"""
import json,re,os,numpy as np
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');TE=248069
A=[a for a in 'RAGWVF' if os.path.exists(B+f'q179c50V_a{a}1.jsonl')];R={a:{x['rid'].split('_')[0]:x for x in map(json.loads,open(B+f'q179c50V_a{a}1.jsonl'))} for a in A};K=sorted(R['R']);assert all(sorted(R[a])==K for a in A);S={a:{k:np.array(R[a][k]['st'],float) for k in K} for a in A};M={}
for k in K:
    g=R['R'][k]['gen'];c=g.index(TE);p=np.zeros((3,len(g)),bool);p[0,2176:c]=1;p[1,c+1:]=1;s='';o=[]
    ids=g[c+1:];off=[0]
    for i in range(len(ids)): off.append(len(T.decode(ids[:i+1],skip_special_tokens=False)))
    s=T.decode(ids,skip_special_tokens=False);j=s.find('"solution"')
    for m in re.finditer(r'"([^"\n]+)"\s*:',s):
        if j>=0 and m.start()>=j:
            for i in range(len(ids)):
                if off[i]<m.end(1) and off[i+1]>m.start(1): p[2,c+1+i]=1
    M[k]=p
rg=np.random.default_rng(229);bt=rg.integers(0,len(K),(4000,len(K)));print('arms',A,'texts',len(K))
for n,nm in enumerate(('thinking after the cut','answer','KEY tokens')):
    print('##',nm,'tokens a text %.0f'%np.mean([M[k][n].sum() for k in K]))
    for what,col,sg in(('loss',0,-1),('entropy',3,1)):
        o={}
        for a in A[1:]:
            v=np.array([sg*(S[a][k][:,col]-S['R'][k][:,col])[M[k][n][len(M[k][n])-len(S['R'][k]):]].mean() for k in K if M[k][n].any()]);b=bt[:,:]%len(v);o[a]=v.mean();print('  ',what,a,'%.5f [%.5f, %.5f]'%(v.mean(),*np.percentile(v[b].mean(1),[2.5,97.5])),'largest text %.3f'%v.max())
        if 'W' in o and 'A' in o and 'G' in o: print('   W / max(A, G) %.1f'%(o['W']/max(o['A'],o['G'],1e-9)))

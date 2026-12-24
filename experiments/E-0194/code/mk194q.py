"""mk194q.py: step 57 specs. Places where F1 / F3m wrote a bare quotation mark inside the explanation string (benchmark texts, JSON breaks there), 40 shortest, one per puzzle. Text forced up to and with that token; exact state + F1's measured loss of old content; number = log-odds of that token. From </think> on the loss stops in: N nothing; XT all; R11, R16 bands; D all heads of 16-23 where F1 loses over .3 more than HX1017 and memory over 40 (16); K_l_h each of them -> ansQ_{0..8}.json"""
import json,re
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';O=B+'E-0194/b/results/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');TE=248069
H=[(17,7),(17,12),(17,16),(17,17),(17,25),(18,8),(18,26),(20,17),(20,27),(21,12),(21,21),(21,24),(22,12),(22,13),(23,16),(23,23)];L=lambda f:map(json.loads,open(f));P={r['group']:r for k in range(8) for r in json.load(open(B+f'E-0191/specs/bF1_{k:02d}.json'))['rows']};Q={}
for a in('F1','F3m'):
    ok={u['id'] for u in L(O+f'pu_{a}_zebra.jsonl') if u['value']<=0 and not u['hit_cap']}
    for w in L(O+f'rows_{a}_zebra.jsonl'):
        g=w['gen_ids']
        if w['id'] not in ok or TE not in g: continue
        t=g.index(TE)+1;s=T.decode(g[t:],skip_special_tokens=False);i=s.find('{');x=s[i:s.rfind('}')+1]
        try: json.loads(x,strict=False);continue
        except json.JSONDecodeError as e: p=e.pos
        if 'delimiter' not in e.msg if False else 0: continue
        q=x.rfind('"',0,p);sol=x.find('"solution"')
        if sol>=0 and p>=sol-3 or q<20: continue
        c=0;n=t
        while n<len(g) and len(T.decode(g[t:n+1],skip_special_tokens=False))<=i+q: n+=1
        tok=T.decode([g[n]])
        if '"' not in tok or re.match(r'\s*\n',x[q+1:]): continue
        if w['id'] not in Q or n<len(Q[w['id']][1]): Q[w['id']]=(a,g[:n+1],t,x[max(0,q-40):q+1],tok)
S=sorted(Q.items(),key=lambda z:len(z[1][1]))[:40];A={'N':[],'XT':[[l,h] for l in range(24) for h in range(32)],'R11':[[l,h] for l in range(11,16) for h in range(32)],'R16':[[l,h] for l in range(16,24) for h in range(32)],'D':H,**{f'K_{l}_{h}':[[l,h]] for l,h in H}};R=[]
for k,(a,h,t,c,tok) in S:
    for n,kp in A.items(): R.append(dict(rid=f'{k}_{n}',group=k,prompt_ids=P[k]['prompt_ids'],hist=h,t_b=len(h),kind='Q',klref=None,actions=[],after='forced',seed=1,n_end=len(h),sched=[[1,['stopq@'+','.join(map(str,range(24)))]]],meta=dict(arm=n,src=a,keep=kp,only=None,t=t,ctx=c,tok=tok)))
M=-(-len(R)//105);print(len(Q),'places,',len(S),'used,',len(A),'arms,',len(R),'rows,',M,'files; longest',len(S[-1][1][1]));[print('  ',v[0],repr(v[3]),repr(v[4])) for _,v in S[:12]]
for i in range(M): json.dump(dict(plan='HX1017',rows=R[i*105:(i+1)*105]),open(B+f'E-0191/specs/ansQ_{i}.json','w'))

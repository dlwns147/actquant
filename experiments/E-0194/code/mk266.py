"""mk266.py (host, python3 -I): step 266, specs of LongProc tom_tracking 8K (release 673ec4c2, on disk since E-0099): 100 of its 200 items (drawn once, seed 266), one sample each, no memory cap (M = 2^40), widths fixed from the prompt's end on, at most 12,288 new tokens, natural end
 q179t66B   state 8 bit nearest + PW, KV 4   joint179f, plan G79b70 (= all heads 8 bit)      k100q_179.sh
 q179t66C   the same, KV 2                                                                   k100q_179.sh
 q179t66F   state 8 bit + PW, arm M's constants (U8a, loss A2F), KV 4   joint179w, no step   k100q_179.sh
 q179t66Xz  state 8 bit + PW, X's write rule, nothing forgotten, KV 4   joint187, no step    k194.sh
 q179t66Xd  state 2 bit from the prompt's end (all 768 heads), X's rule, KV 4                k194.sh
 q179t66Xe  the same, KV 2 (all 64 units)                                                    k194.sh
 q179t66A   rows for ref266.py (vLLM: W4 weights, BF16 state and KV)
 F - Z = forgetting alone and D - Z = state width alone; F - B, D - B also change the rounding of the write (nearest > quad + RSR)
 smokes q179t6sB F Xz Xe: one text outside the 100, two samples in two slots, 1,200 new tokens"""
import json,os,sys,site
H=os.path.dirname(os.path.abspath(__file__));sys.path+=[site.getusersitepackages(),H];import numpy as np,grade266 as G,tokenizers
from verify179 import walk
import mk179 as K9
SP=G.D+'E-0191/specs/';T=12288;M=1<<40;UB=K9.UB;rd=lambda n:json.load(open(SP+n+'.json'))
def head(n): return {k:v for k,v in rd(n).items() if k!='rows'}
def put(n,d):
    f=SP+n+'.json';t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,f+' is on file with other content'
    if not os.path.exists(f): open(f,'w').write(t)
def main():
    tok=tokenizers.Tokenizer.from_file(G.TK);X=json.load(open(G.R+'data/tom_tracking/tom_tracking_8k.json'));tpl=G.template();ids=lambda t:tok.encode(t,add_special_tokens=False).ids
    L=[len(ids(x['solution'])) for x in X];P=[ids(tpl(x)) for x in X];print(f'{len(X)} items; reference tokens min {min(L)} median {np.median(L):.0f} max {max(L)}, over {T}: {sum(l+1>T for l in L)}; prompt tokens {min(map(len,P))} to {max(map(len,P))}')
    for x in X: G.item(x,tok,tpl(x))
    print('the rule gives the reference in all',len(X));o=np.random.default_rng(266).permutation(len(X)).tolist();pick,sm=sorted(o[:100]),o[100:101];hB,hF,hX=head('q179b70G0'),head('q179b60Q0'),head('q179b60X0');assert hB['plan']=='G79b70' and hB['pb']==UB and set(json.load(open(H+'/wid212.json'))['G79b70'])=={8} and hF['cmp']=='U8a' and hX['cmp']=='U8z' and all(h['kvsign']==1 for h in(hB,hF,hX));kv2=[[r,l,h,2] for r in 'KV' for l in range(8) for h in range(4)]
    def rows(a,I,n_end):
        R=[]
        for i in I:
            p=len(P[i]);g=f'tom8k_{i:03d}';m=dict(item=f'longproc|tom_tracking_8k|{i}',idx=i,task='tom',label='step266',arm='d79t66'+a,M=M,last=p+n_end,len0=L[i],gate=1,res='A2F' if a=='F' else 'NONE')
            if a in 'BC': m.update(j='SPs',plan='G79b70',kvw=4 if a=='B' else 2,state=UB)
            elif a!='A':
                e={}
                if a in('Xd','Xe'): e['m']=[[2,list(range(768))]]
                if a=='Xe': e['l']=kv2
                m.update(j='Tab',plan='A2',tab=[[p,e]] if e else [])
            R.append(dict(rid=f'{g}_79t66{a}',group=g,prompt_ids=P[i],hist=[],kind='Q',t_b=1,actions=[],sched=[[1,['rsr']]],after='free',seed=2660000+i,n_end=n_end,klref=None,meta=m))
        return R
    for a in('A','B','C','F','Xz','Xd','Xe'):
        h=dict(hB if a in 'BC' else hF if a=='F' else hX,mf=100) if a!='A' else {}
        for n,I,t in((f'q179t66{a}',pick,T),(f'q179t6s{a}',sm,1200)):
            if n[6]=='s' and a in('A','C','Xd'): continue
            R=rows(a,I,t)
            if n[6]=='s': R.append(dict(R[0],rid=R[0]['rid']+'b',seed=R[0]['seed']+1000))
            put(n,dict(h,rows=R));z='rows for vLLM'
            if a!='A':
                S=set()
                for x in R:
                    p=len(x['prompt_ids'])
                    if a in 'BC': w=K9.walk(x,p+t);S.add((UB,tuple(x['meta']['kvw'] if q==0 else 0 for q in range(1))));assert max(w)==p+t
                    else: w=walk(x['meta']['tab'],p,p+t,M,every=False);S|={(v[1],tuple(v[2])) for v in w.values()}
                    mx=max(v[0] for v in w.values())
                assert len(S)==1,S;z=f'state bytes {next(iter(S))[0]}, KV {"width" if a in "BC" else "units at 4, 3, 2 bit"} {next(iter(S))[1]}; last row holds at most {mx/1e6:.0f} MB'
            print(n,len(R),'rows;',h.get('driver'),h.get('cmp'),'|',z)
if __name__=='__main__': main()

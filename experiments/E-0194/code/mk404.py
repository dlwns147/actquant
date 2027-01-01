"""mk404.py CELL .. [write] (host; CELL u50 r50): step 404, round i36 (Codex; branch of i35 'the queue leads the best fixed width by 3'): does the INTERLEAVING of state and KV by our two prices earn anything over a plain rule with the same units, orders, final widths and reach? An ablation of our own form, no rival: if the plain rule does as well, the method becomes the plain rule (user 12-27: "우리의 할당 방법이 그렇게 나오면 그렇게 가면 되는거 아닌가")
 Oj (L8)  state 8 bit, KV 4; when the next token does not fit: KV units one step at a time in our order, all 128 steps; only then state heads, one step at a time in the order Og cuts them
 Ol (L5)  the same after the state is set to GGA+PW mean 5 bit (G79g5) at the first multiple of 128 after the prompt that is 256 or more; steps a head has already passed are skipped
Differs from Og: the order between state and KV alone (Ol: also when the cheap part of the state falls). Code, cap .50, reach, prompts, seeds, 100 slots: the same
FROZEN 2027-01-01 before output; whole right rate, 200 items x 2 seeds a cell, 8K (Og = mean of Og and Ov) and 4K with equal weight, an item's rows together, 97.5 % for two arms, M = 3
 KEEP the joint prices: Og - Oj and Og - Ol both >= 3 with the interval above 0 | RETIRE them: the upper end against either < 3: the simpler schedule is taken | else open, parked
 Oj against Ol tells early state protection (Oj) from late release of a well placed state (Ol). Beside: ended, both ended, maths, puzzles, share of Og's right texts that end after the first unlike step (the most an arm can lose)
Forecast (lead): Og - Oj +3, Og - Ol +4; Codex: KV first recovers most of the joint lead"""
import json,sys,numpy as np
AV,sys.argv=sys.argv,sys.argv[:1];import mk391c as B
K9,S,V,J=B.K9,B.S,B.V,B.J;G5=json.load(open('wid214.json'))['G79g5'];RS='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
def build(so,st,p,L,M):
    s=[8]*768;u=[4]*64;q=i=0;E=[]
    for n in S.grid(p,p+L):
        for h,w in st.get(n,{}).items(): s[h]=w;E.append((n,'s',h,w))
        a=96+sum(map(K9.c,s))+K9.WIN
        while a+K9.kvb(n//128,u)>M and q<128: j,w=B.OWN[q];assert u[j]==w+1;u[j]=w;q+=1;E.append((n,'k',j,w))
        new={}
        while a+K9.kvb(n//128,u)>M and i<len(so):
            h,w=so[i];i+=1
            if w<s[h]: a+=K9.c(w)-K9.c(s[h]);s[h]=w;new[h]=w
        E+=[(n,'s',h,w) for h,w in new.items()]
        if a+K9.kvb(n//128,u)>M: return [e for e in E if e[0]<n],n-1
    return E,p+L
for c in [a for a in AV[1:] if a!='write']:
    memo={};ex={'j':[],'l':[]};side=json.load(open(RS+f'side_q179{c}Og.json'))['rows'];T=[]
    for k in '01':
        D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));R={'j':[],'l':[]}
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
            if key not in memo:
                so=[(h,w) for n,e in m['tab'] for w,g in e.get('m',[]) for h in g];f=next(n for n in S.grid(p,p+L) if n>p and n>=256);w0=V.walk(m['tab'],p,p+L,m['M'],False,False);z={}
                for a,st in(('j',{}),('l',{f:{h:int(w) for h,w in enumerate(G5) if w<8}})):
                    e,r=build(so,st,p,L,m['M']);t=J(S.table(e,'Q'));w=V.walk(t,p,p+L,m['M'],False,False);assert max(w)==max(w0),('reach',p,a,max(w),max(w0));d=next((n for n in w0 if w[n]!=w0[n]),10**9);z[a]=(t,d-p);T.append((a,d-p,next(n for n,e in t if e.get('m') and n>f)-p,next(n for n,e in t if 'l' in e)-p,np.mean([w[n][1]/w0[n][1] for n in w0 if n>p+L/2]),w[max(w)][1]/w0[max(w)][1],max(w)-p))
                memo[key]=z
            for a in 'jl':
                z=J(y);assert z['rid'].count('79'+c+'Og')==1;z['rid']=z['rid'].replace('79'+c+'Og','79'+c+'O'+a);z['meta'].update(tab=memo[key][a][0],arm='d79'+c+'O'+a,label='step404',by='step 404: all KV steps first, then state heads in Og order'+(' after mean 5 bit' if a=='l' else ''));R[a].append(z)
        for a in 'jl': 'write' in AV and json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R[a]),open(f'{K9.SP}/q179{c}O{a}{k}.json','x'))
    fd={a:{p:v[a][1] for (p,_,_),v in memo.items()} for a in 'jl'}
    for a in 'jl': v=np.array([t[1:] for t in T if t[0]==a]);print(c,'O'+a,len(memo),'tables (means, new tokens): first unlike token %d, first state cut of the late queue %d, first KV step %d, state bytes / Og over the second half %.2f, at the end %.3f, reach %d'%tuple(v.mean(0)),'| right texts of Og that end after the first unlike token: %.1f of %.1f points'%(100*np.mean([x['right'] and x['n']>fd[a][x['p']] for x in side.values()]),100*np.mean([x['right'] for x in side.values()])))

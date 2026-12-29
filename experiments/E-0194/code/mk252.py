"""mk252.py (host): step 252, WHICH heads carry the broken JSON (c176: Opus slow heads; Fable, Gemini fast heads). From step 250's specs (N8 .60, all 573 rise at the boundary before </think>) with ONE change: the rise of one group waits for the next boundary (as in step 248), the other group's stays early.  g: the 411 fast heads early, the 162 slow late | h: the 162 slow early, the 411 fast late. KV cuts, final widths, texts, seeds as there; waiting only lowers bytes
FROZEN before any output, unparsable share of the 193 closed puzzles (all late 19.7 %, all early 1.0 %): a group is THE carrier if its late rise alone gives >= 10.4 % (half of the harm) and the other's <= 5.2 %; both >= 5.2 %: carried by both; both < 5.2 %: only together
Forecast (lead): slow late 5 %, fast late 13 %: the fast heads (half life < 32 tokens on average), against 'a head forgets what the text would have forgotten anyway'"""
import json,numpy as np
from verify245 import walk
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/'
A=set(np.load(D+'E-0194/set248.npy').tolist());SL=A&{int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162']};FA=A-SL;print(len(SL),'slow,',len(FA),'fast')
for c,late in(('g',SL),('h',FA)):
    for z in '01':
        d=json.load(open(SP+f'q179c50V_xb60{z}.json'));mv=dr=0
        for r in d['rows']:
            p=len(r['prompt_ids']);k=len(r['hist']);n1=(p+k)//128*128;nh=n1+128;T={n:e for n,e in r['meta']['tab']};w=[8]*768
            for n in sorted(T):
                if n<n1:
                    for b,q,g in T[n].get('v',[]):
                        for h in g: w[h]=b
            e=T[n1];keep=[];mo=[]
            for b,q,g in e.get('v',[]):
                a=[h for h in g if h in late and b>w[h]];f=[h for h in g if h not in set(a)]
                if f: keep.append([b,q,f])
                if a: mo.append([b,q,a])
            ne=T.get(nh,{});has={h for b,q,g in ne.get('v',[]) for h in g};mo2=[]
            for b,q,g in mo:
                a=[h for h in g if h not in has];mv+=len(a);dr+=len(g)-len(a)
                if a: mo2.append([b,q,a])
            for h in has:
                if any(h in g for _,_,g in mo): b=[b for b,q,g in ne['v'] if h in g][0];assert b!=w[h],'a head would step to its own width'
            e={**({'v':keep} if keep else {}),**({'l':e['l']} if 'l' in e else {})}
            if e: T[n1]=e
            else: del T[n1]
            if mo2: T[nh]={**ne,'v':ne.get('v',[])+mo2}
            t=[[n,T[n]] for n in sorted(T)];v=walk(t,d['k0'],p,p+r['n_end'],r['meta']['M'],all_=False,every=False);v0=walk(r['meta']['tab'],d['k0'],p,p+r['n_end'],r['meta']['M'],all_=False,every=False);assert max(v)==max(v0) and v[max(v)]==v0[max(v0)]
            r['meta']['tab']=t;r['meta']['arm']='s252'+c;r['meta']['by']='step 252';r['rid']=r['rid'].replace('_250','_252'+c)
        n=f'q179c50V_{c}b60{z}';json.dump(d,open(SP+n+'.json','w'));print(n,len(d['rows']),'texts; head rises moved',mv,'dropped for a later step at the same token',dr,flush=True)

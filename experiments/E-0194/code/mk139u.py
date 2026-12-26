"""mk139u.py (host or container): step 139 (c), rule LzU (state 8 bit + queue + compensation first, then once to the end plan). Drivers joint139u.py (FA, FC), joint139us.py (FH).
  go: bd39FA_{00..07} (end plan E32) from bd39EA_*, bd39FC_{00..07} (DB7) from bd39EC_*, bd39FH_{00..06} (HX1017, 410 hard items, signed KV code) from bd15AL_*: rows, order, seeds, caps, parts unchanged; only j, sched, rid, arm and the plan fields differ. Walks the ledger of every row first
  smoke: s139u (E32, 6 rows of one text), s139ua (plain cmp191.py, plan U8 + U8u), s139ub (joint134.py, E32, LzO); s139us (HX1017, signed code), s139ud (= s139ua, own copy: the two smokes may run at once), s139uc (joint123.py, LzO)
  num: the ledger numbers    check SPEC..: OUT.j107.npz against simU at every token    same: s139u against its references    sames: s139us
  end ARM (FA FC FH): texts that ended inside the thinking, tokens replayed, end token -> </think>, then free to the cap -> e35_d39ARM (= mk134.py end)
simU = mk107.sim, the closed formula written apart from the drivers' Row, with the bytes of the first stage in place of the FP16 state's"""
import json,os,sys
import mk107 as K7
R=K7.R;E=K7.E;blk=K7.blk;FAR=1<<40;M=60245344;CAP=8192;UB=768*(8*2048+512)+8*264*768+96;WIN,B3=8388608,851968;XB=25165824;CO=E[:-len('E-0194/b/')]+'E-0191/out/coef/'
EP=dict(FA=('E32','P124_E32',6997856,589824,'bd39EA'),FC=('DB7','P103_DB7',6998368,589824,'bd39EC'),FH=('HX1017','HX1017_u2',6997856,598016,'bd15AL'));rd=K7.rd;assert UB==14598240
def simU(j,p,end,m,pb,b2,xb=UB): K7.PB,K7.XB,K7.B2=pb,xb,b2;return K7.sim('KB' if j=='LzO' else 'JB',p,end,m)      # {n: (first stage, 2-bit blocks, bytes)}
b2of=lambda d:598016 if d.get('kv2')=='signed' else 589824
def out(n,rows,a,**k): pl,cm,pb,_,_=EP[a];assert all(any(os.path.exists(f+c+'_cmp.npz') for f in(CO,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','E-0191','calls','coef',''))) for c in(cm,'U8u'));json.dump(dict(dict(plan='U8',cmp='U8u',ub=UB,plan2=pl,cmp2=cm,pb=pb,mode='gen',**(dict(kv2='signed',cvt='slope') if a=='FH' else {})),**k,rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
ev=lambda F:(next((n for n in F if F[n][1]),-1),next((n for n in F if not F[n][0]),-1))
def again(F): c=ev(F)[1];return next((n for n in F if n>c>0 and F[n][1]>F[c][1]),-1)
rng=lambda v:(lambda v:f'{min(v)} to {max(v)} ({len(v)})' if v else 'never')([x for x in v if x>0])
def go():
    for a,(pl,cm,pb,b2,src) in EP.items():
        n=8 if a!='FH' else 7;S=[rd(f'{src}_{k:02d}') for k in range(n)];X=[x for s in S for x in s['rows']];assert len(X)==(634 if n==8 else 410)==len({x['group'] for x in X}) and all(s['plan']==pl and s['cmp']==cm and s['pb']==pb and s.get('kv2')==('signed' if n==7 else None) for s in S) and all(x['meta']['M']==M and x['n_end']==CAP and not x['hist'] and x['meta']['j']==('LzK' if n==8 else 'LzO') for x in X)
        F={p:simU('LzU',p,p+CAP,M,pb,b2) for p in {len(x['prompt_ids']) for x in X}};assert all(None not in f.values() and max(v[2] for v in f.values())<=M for f in F.values());print(f'{a} {pl}: every row fits at every token, largest ledger {max(v[2] for f in F.values() for v in f.values())} of {M}; if the text runs to {CAP}: first KV block to 2 bit at {rng([ev(f)[0] for f in F.values()])}, state converted at {rng([ev(f)[1] for f in F.values()])}, KV lowered again from {rng([again(f) for f in F.values()])}')
        for k,s in enumerate(S): out(f'bd39{a}_{k:02d}',[dict(x,rid=x['group']+'_39'+a,sched=[[1,['rsr']]],meta=dict(x['meta'],arm='d39'+a,j='LzU')) for x in s['rows']],a)
def smoke():
    G=min((r for k in range(8) for r in K7.slim(E+f'HC_{k:02d}.jsonl') if 150<len(r['prompt_ids'])<256 and len(r['gen'])>8000),key=lambda r:r['group']);s=next(x for k in range(8) for x in rd(f'bd39EA_{k:02d}')['rows'] if x['group']==G['group']);p=len(s['prompt_ids']);assert s['prompt_ids']==G['prompt_ids'];print('text',s['group'],'prompt',p)
    for nm,a in(('s139u','FA'),('s139us','FH')):
        pl,cm,pb,b2,_=EP[a];c=UB+WIN+4*b2+100000;d=pb+WIN+blk(p+2060)*b2+100000;g=lambda i,j,m,n:dict(s,rid=f'{i}_{j}',sched=[[1,['rsr']]],n_end=n,meta=dict(s['meta'],arm='s'+j,j=j,M=m,last=p+n));S=[g(0,'LzU',FAR,1200),g(1,'LzU',c,2060),g(2,'LzO',FAR,1200),g(3,'LzO',d,2060),g(4,'LzU',c+2*b2,2060),g(5,'LzU',c,2060)]
        for x in S: F=simU(x['meta']['j'],p,p+x['n_end'],x['meta']['M'],pb,b2);assert None not in F.values(),x['rid'];print(' ',x['rid'],'2 bit from, converted at, lowered again',*ev(F)[:1],ev(F)[1],again(F))
        F=simU('LzU',p,p+2060,c,pb,b2);assert 0<ev(F)[0]<ev(F)[1]<again(F)<p+1960;out(nm,S,a)
        r=[dict(S[3 if i==1 else 2],rid=f'b{i}') for i in range(6)];q=dict(plan=pl,cmp=cm,mode='gen',pb=pb,rows=r,**(dict(kv2='signed',cvt='slope') if a=='FH' else {}));json.dump(q,open(R+('s139ub' if a=='FA' else 's139uc')+'.json','w'))
        json.dump(dict(plan='U8',cmp='U8u',mode='gen',rows=[dict(S[0],rid=f'a{i}') for i in range(6)]),open(R+('s139ua' if a=='FA' else 's139ud')+'.json','w'))
def num():
    n=768*128*128;print(f'first stage {UB} B = codes {768*16384} + FP16 scales {768*512} + queue 8 x 264 x 768 = {8*264*768} + counters 96; {UB*8/n:.3f} bits a value ({(UB-8*264*768-96)*8/n:.3f} without the queue); end plan HX1017 / E32 6997856 B = {6997856*8/n:.3f} (same queue inside: codes + scales {(6997856-1622112)*8/n:.3f}); FP16 {XB} B = 16')
    for p in(100,512,1543):
        for a in('FA','FC','FH'):
            _,_,pb,b2,_=EP[a];f=lambda j,xb:simU(j,p,p+CAP,M,pb,b2,xb);A,K,O=f('LzU',UB),f('LzU',XB),f('LzO',UB);last=p+CAP;g=lambda F:f'KV lowered from {ev(F)[0]}, state converted at {ev(F)[1]}, KV again from {again(F)}, 2-bit blocks at the last token {F[last][1]} of {blk(last)}';print(f'{a} prompt {p}: LzU {g(A)} | LzK (FP16) {g(K)} | LzO KV lowered from {ev(O)[0]}, {O[last][1]} of {blk(last)}')
def npz(n):
    import numpy as np;return {k:v for k,v in np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()}
def checkq(q,d):
    o=[]
    for r,x in enumerate(d['rows']):
        m=x['meta'];p=len(x['prompt_ids']);la=int(q['last'][r]);F=simU(m['j'],p,la,m['M'],d['pb'],b2of(d));assert la>p and None not in F.values(),(x['rid'],'does not fit')
        for n in range(p+1,la+1): assert q['ledger'][r,n]==F[n][2]<=m['M'] and q['n2'][r,n]==F[n][1],(x['rid'],n,int(q['ledger'][r,n]),int(q['n2'][r,n]),F[n])
        a,c=ev(F);assert int(q['first'][r])==a and int(q['state'][r])==(p if m['j']=='LzO' else c),(x['rid'],int(q['first'][r]),int(q['state'][r]),a,c);o.append(f'{x["rid"]}: prompt {p}, {la-p} tokens, KV lowered from {a}, state converted at {c if m["j"]=="LzU" else "-"}, KV again from {again(F) if m["j"]=="LzU" else "-"}, largest ledger {max(v[2] for v in F.values())} of {m["M"]}')
    return '\n  '.join(['ledger, 2-bit blocks and both switches equal the formula at every token, never over the cap']+(o if len(o)<7 else []))
def check(names):
    bad=0
    for n in names:
        try: print(n,checkq(npz(n),rd(n)),'PASS')
        except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
    return bad
class V: bad=0
def G(n): d={r['rid']:r for r in map(json.loads,open(E+n+'.jsonl'))};return [d[x['rid']] for x in rd(n)['rows']]
def whole(s,x,y,k,ln=0):
    u,v=x['st'],y['st'];m=min(len(u),len(v));t=next((t for t in range(m) if u[t]!=v[t]),-1);ok=k>0 and m>=k and (t<0 or t>=k) and x['gen'][:k]==y['gen'][:k] and (not ln or x['gen'][:ln]==y['gen'][:ln]);V.bad+=not ok;print(f'{s}: tokens and log-probabilities equal in the first {k} steps ({m} in both), first other step {t}','PASS' if ok else 'FAIL');return t
def same(n,o):
    a,u,b=G(n),G('s139ua' if o=='s139ub' else 's139ud'),G(o);q=npz(n);p=len(a[0]['prompt_ids']);L=lambda *x:min(len(y['st']) for y in x);f=int(q['first'][1])-p;c=int(q['state'][1]);j='joint134.py' if o=='s139ub' else 'joint123.py'
    whole('LzU, unreachable cap = plain driver (cmp191.py), plan U8 + U8u, KV 3 bit',a[0],u[0],max(800,L(a[0],u[0])),1200);t=whole('LzU, small cap = LzU, unreachable cap, before its first lowering',a[1],a[0],f)
    if t<0: V.bad+=1;print('  and never different: the switches did nothing FAIL')
    whole('LzU, larger cap = small cap, before the first switch of the smaller',a[4],a[1],f);whole('repeated row',a[1],a[5],max(800,L(a[1],a[5])),2060);whole(f'LzO, unreachable cap = {j}, end plan from the first token',a[2],b[0],max(800,L(a[2],b[0])),1200);whole(f'LzO, small cap = {j}',a[3],b[1],max(800,L(a[3],b[1])),2060)
    e=a[1]['st'];late=int(q['last'][1])-c;print(f'state converted after {c-p} steps, {late} tokens after it, mean log-probability of the drawn tokens before {sum(z[0] for z in e[:c-p])/(c-p):.3f}, after {sum(z[0] for z in e[c-p:])/max(late,1):.3f}, mean entropy {sum(z[3] for z in e[:c-p])/(c-p):.3f} / {sum(z[3] for z in e[c-p:])/max(late,1):.3f}')
    if not(c>0 and late>600): V.bad+=1;print('  the text ended too early after the conversion FAIL')
    return V.bad
def end(a):
    import glob;o=[];TE=K7.TE;N=0
    for f in sorted(glob.glob(R+f'bd39{a}_0?.json')):
        n=os.path.basename(f)[:-5];h_=E+n[1:]+'.jsonl';open(h_+'.info.json');S={x['group']:x for x in rd(n)['rows']};Z={r['group']:r for r in K7.slim(h_)};assert set(Z)==set(S)
        for g,x in S.items():
            r=Z[g];h=list(r['gen']);N+=1;assert r['stopped'] or len(h)==CAP
            if not r['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h),after='free');o.append(x)
    assert N==(410 if a=='FH' else 634),N;print(a,len(o),'of',N,'ended inside the thinking');o and out(f'e35_d39{a}',o,a)
if __name__=='__main__':
    c,a=(sys.argv+[''])[1],sys.argv[2:];f=dict(go=go,smoke=smoke,num=num,check=lambda:check(a),same=lambda:same('s139u','s139ub'),sames=lambda:same('s139us','s139uc'),end=lambda:[end(x) for x in a] and 0);assert c in f,__doc__;sys.exit(1 if f[c]() else 0)

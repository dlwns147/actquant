"""mk146.py (host or container): step 146, measured peak of the arms JS, JB (= JS with both states held at the conversion), JK, K, S, P (PM-KVQ) with true packed storage (peak146.py). Every arm is FORCED along its own recorded text of the accuracy run and,
where that text ends before the class limit, along the tail (same places) of the longest recorded text of the item, so that every arm is measured up to the last token the limit was set for. Sizes depend on token counts only.
  pick        the text of N4 and of N8: least room at JS's conversion among the texts (seed 1) with files of all five arms in which JS's own text also reaches 2 bit; ties: longest own texts
  go          -> specs s146JS JB JK K S P (smoke, short text) and bd46a*, bd46b*
  check SPEC..  OUT.p146.json: ledger and widths at every new block against the closed formulas of the accuracy runs (mk144.simJ, mk140.simS, mk138b.simP); prints no score"""
import json,os,sys,glob
import mk144 as Y,mk140 as M0
K8=Y.M.K;R,E=Y.R,Y.E;blk=Y.blk;PB,WIN,UB=Y.PB,Y.WIN,Y.UB;ARM=dict(JS=('d44','HjS'),JK=('d44','HjK'),K=('d40','HKs'),S=('d40','SPs'),P=('d40','PMK'));LIM=dict(a=5120,b=12288);T1=K8.T1
def files(c,a): return [f for f in sorted(glob.glob(E+f'{ARM[a][0]}{c}{a}_0[0-3].jsonl.j107.npz'))]
def pick(c):
    import numpy as np;T={}
    for a in ARM:
        for f in files(c,a):
            z=np.load(f)
            for i,r in enumerate(z['rids'].tolist()): T.setdefault((r.split('_')[0],r[-1]),{})[a]=(int(z['plen'][i]),int(z['last'][i]),int(z['M'][i]),f)
    o=[]
    for g,v in T.items():
        if len(v)<5 or g[1]!='1': continue
        p,la,m,_=v['JS'];F=Y.simJ('HjS',p,la,m);s=Y.sx(F)
        if s>0 and any(x[0][2] for x in F.values()): o.append((m-(F[s-1] if s-1 in F else F[p+1])[1],-min(v[a][1]-p for a in v),g,v,s))
    o.sort(key=lambda x:x[:3]);r=o[0];print(c,'texts with files of all arms',sum(len(v)==5 for v in T.values()),', JS converts and reaches 2 bit in',len(o),'| taken',r[2],'prompt',r[3]['JS'][0],'limit',r[3]['JS'][2],'room before the conversion',r[0],'at',r[4],'cached tokens; own texts',{a:r[3][a][1]-r[3][a][0]+1 for a in ARM});return r
def head(a): return Y.head() if a[0]=='J' else dict(Y.hx,ub=UB)
def row(x,rid,own,tail,L,**m): h=list(own)[:L]+list(tail)[len(own):L];assert len(h)==L,(rid,len(h));return dict(x,rid=rid,hist=h,t_b=L,n_end=L,after='forced',sched=[[1,['rsr']]],actions=[],meta=dict(x['meta'],own=min(len(own),L),**m))
dump=lambda n,a,x:json.dump(dict(head(a),rows=[x]),open(R+n+'.json','w'))
def go():
    for c in 'ab':
        r=pick(c);g,s=r[2];X,G={},{}
        for a in ARM:
            n=os.path.basename(r[3][a][3])[:-len('.jsonl.j107.npz')];X[a]=next(x for x in Y.rd('b'+n)['rows'] if x['group']==g and x['rid'][-1]==s);G[a]=next(q for q in map(json.loads,open(E+n+'.jsonl')) if q['rid']==X[a]['rid'])['gen'];assert X[a]['meta']['j']==ARM[a][1] and X[a]['prompt_ids']==X['JS']['prompt_ids'] and X[a]['meta']['M']==X['JS']['meta']['M']
        t=max(G.values(),key=len);L=LIM[c];assert len(t)==L==X['JS']['n_end']
        for a in(*ARM,'JB'): b='JS' if a=='JB' else a;dump(f'bd46{c}{a}',a,row(X[b],f'{g}_46{c}{a}',G[b],t,L,both=int(a=='JB'),src=X[b]['rid'],srcf=os.path.basename(r[3][b][3])[:-9]))
        print(f'bd46{c}: ',{a:len(v) for a,v in G.items()},'own tokens, all forced to',L)
    s=Y.rd('s144')['rows'];O={r['rid']:r['gen'] for r in map(json.loads,open(E+'s144.jsonl'))};q=Y.rd('s138P')['rows'];Q={r['rid']:r['gen'] for r in map(json.loads,open(E+'s138P.jsonl'))};f=lambda a,x,g,L,**m:dump('s146'+a,a,row(x,f"{x['group']}_s146{a}",g,g,L,src=x['rid'],**m))
    for a,i in(('JS',1),('JK',2),('K',3)): f(a,s[i],O[s[i]['rid']],len(O[s[i]['rid']]),both=0,srcf='s144.jsonl')
    f('JB',s[1],O[s[1]['rid']],len(O[s[1]['rid']]),both=1,srcf='s144.jsonl');f('P',q[1],Q[q[1]['rid']],len(Q[q[1]['rid']]),both=0,srcf='s138P.jsonl');x=dict(s[4],meta=dict(s[4]['meta'],j='SPs'));f('S',x,O[s[4]['rid']],len(O[s[4]['rid']]),both=0,srcf='')
    for a in('JS','JK','K','P','S'): x=Y.rd('s146'+a)['rows'][0];print('s146'+a,'prompt',len(x['prompt_ids']),'forced',x['n_end'],'limit',x['meta']['M'])
def sim(x,end):
    p=len(x['prompt_ids']);m=x['meta'];j=m['j']
    if j=='SPs': return {n:([0,0,v[1]],v[2],False) for n,v in M0.simS(p,end,m['M']).items()}
    if j=='PMK': return {n:([v[0],blk(n)],v[1],False) for n,v in K8.simP(p,end,m['pmk']['fin'],m['pmk']['nb']).items()}
    return Y.simJ(j,p,end,m['M'])
def check(q,d):
    x=d['rows'][0];p=q['plen'];F=sim(x,q['end']);s=[e for e in q['events'] if e['kind']=='stored'];assert not q['bad'],q['bad'][:3];ns=[n for n in range(p+1,q['end']) if blk(n)!=blk(n-1)];assert [e['n'] for e in s[1:]]==ns and q['M']==x['meta']['M'],('a new block was not measured',len(s),len(ns))
    for e in s[1:]: assert (e['widths'],e['ledger'],e['x'])==(F[e['n']][0],F[e['n']][1],F[e['n']][2]) and e['ledger']<=q['M'],(e['n'],e['widths'],e['ledger'],F[e['n']])
    if x['meta']['j'][:2]=='Hj': assert q['sx']==Y.sx(F),(q['sx'],Y.sx(F))
    return len(s)
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        bad=0
        for n in v:
            try: print(n,'ledger, widths and conversion = the formula at all',check(json.load(open(E+(n[1:] if n[0]=='b' else n)+'.jsonl.p146.json')),Y.rd(n)),'measured points PASS')
            except (AssertionError,OSError) as e: print(n,'FAIL',str(e)[:400]);bad=1
        sys.exit(bad)
    dict(go=go,pick=lambda:[pick(c) for c in 'ab'])[w](*v)

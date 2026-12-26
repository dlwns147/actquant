"""mk147.py (host or container; python3): step 147, arms K, JS, JK of step 144 (unchanged: mk144.py, mk140h.py, joint144.py, joint140h.py, pinned by md5) on the fresh items F4.json. Limit a text, 5,120 tokens, seeds rule 1400000 x seed + idx, order and parts of mk140.py
  go        F4.json -> bd47aK_00..07, bd47aJS_00..07, bd47aJK_00..07 (first half seed 1); walks every ledger by the closed formulas first
  same      the same builder on N4.json gives bd40aK_*, bd44aJS_*, bd44aJK_* as they are on file (only names differ); writes nothing
  check SPEC..   OUT.j107.npz against the formulas at every token; JS also against arm K as it ran (same part, if on file)
  end ARM   (aK aJS aJK) texts that ended inside the thinking, end token -> </think> -> e35_d47ARM
  grade ARM container, CPU: grade140.py with these names -> E-0194/b/results/pu_d47ARM_{math,zebra}.jsonl. Prints no score"""
import json,os,sys,glob,hashlib
HERE=os.path.dirname(os.path.abspath(__file__));V=os.path.normpath(os.path.join(HERE,'..','..','E-0198','code'));sys.path[:0]=[HERE,V]
PIN={HERE+'/mk144.py':'5490a02344f390297e45ee8c6c872313',HERE+'/joint144.py':'68202a3a69cc5e0870dada0f435dd0f2',HERE+'/mk140.py':'47aa4332fcee24a72c84e4cbb7f41ccc',HERE+'/grade140.py':'479610e107a23f11eaffc21b56b95803',HERE+'/mk138b.py':'6d47e10971fa011d95dba9b46585475c',HERE+'/mk139u.py':'3da61aea0b3231933f51764e3eeef5f9',V+'/mk140h.py':'dc69f60affa3c353c73ddc4d34a72d47',V+'/joint140h.py':'54158fe5206a33f1d12396c5bc9e33ac'}
for f,m in PIN.items(): assert hashlib.md5(open(f,'rb').read()).hexdigest()==m,(f,'is not the file of step 144')
import mk144 as X
M,R,E,blk,UB,PB=X.M,X.R,X.E,X.blk,X.UB,X.PB;KIND=dict(K='HKs',JS='HjS',JK='HjK');L=5120;PAN=E[:-2]+'panel147/F4.json'
def specs(I,tag,label,out):
    """as mk140.go (order, parts, rows), arms as mk140h.go / mkK.py and mk144.go"""
    I=sorted(I,key=lambda x:len(x['prompt_ids']));k=-(-len(I)//50);assert len({x['group'] for x in I})==len(I)
    for a,j in KIND.items():
        g=dict(state=[],first3=[],first2=[])
        for x in I:
            p=len(x['prompt_ids']);m=M.cap(p,L);F=X.simJ(j,p,p+L,m);assert None not in F.values() and max(v[1] for v in F.values())<=m,(a,x['group'],'does not fit');s=X.sx(F) if a!='K' else -1;g['state'].append(s-p if s>0 else 0)
            for q,i in(('first3',1),('first2',2)): g[q].append(next((n-p for n,v in F.items() if sum(v[0][i:])),0))
        print(f'{a}: every text fits at every token | written tokens at the first lowering to 3 bit',M.rng(g['first3']),'| to 2 bit',M.rng(g['first2']),'| conversion of the state',M.rng(g['state']))
        for s in(1,2):
            for i in range(k):
                o=[]
                for x in I[i::k]:
                    p=len(x['prompt_ids']);m=dict(item=x['item'],idx=x['idx'],task=x['task'],gold=x['gold'],label=label,plan='HX1017',bin='F4',level=x['level'],subject=x['subject'],arm=f'd{tag[2:]}{a}',j=j,M=M.cap(p,L),last=p+L,len1=x['len1'],len2=x['len2'])
                    o.append(dict(rid=f"{x['group']}_{tag[2:]}{a}{s}",group=x['group'],prompt_ids=x['prompt_ids'],hist=[],kind='Q',t_b=1,actions=[],sched=[[1,['rsr']]],after='free',seed=1400000*s+int(x['idx'])%1000000,n_end=L,klref=None,meta=m))
                out(f'{tag}{a}_{(s-1)*k+i:02d}',a,dict(X.head() if a!='K' else X.hx,rows=o))
def go():
    F=json.load(open(PAN));I=F['items'];print('F4',len(I),'items, rule',F['rule'],'| short:',F['short'],{t:sum(x['task']==t for x in I) for t in('math','zebra')},'| limits',min(M.cap(len(x['prompt_ids']),L) for x in I),'to',max(M.cap(len(x['prompt_ids']),L) for x in I),'B | longest prompt',max(len(x['prompt_ids']) for x in I));n=[]
    def w(q,a,d):
        f=R+q+'.json';assert not os.path.exists(f) or json.load(open(f))==d,(q,'is on file with other content');json.dump(d,open(f,'w'));n.append((q,len(d['rows']),{x['rid'][-1] for x in d['rows']}))
    specs(I,'bd47a','step147',w);print(*[f'{q} {k} rows seed {"".join(s)}' for q,k,s in n],sep='\n')
def same():
    I=json.load(open(E[:-2]+'panel140/N4.json'))['items'];c={}
    def w(q,a,d):
        old=('bd40a' if a=='K' else 'bd44a')+a+q[-3:];o=json.load(open(R+old+'.json'));t='_40aK' if a=='K' else '_44a'+a
        for x,y in zip(d['rows'],o['rows']): x['rid']=x['rid'].replace('_47a'+a,t);x['meta'].update(label=y['meta']['label'],arm=y['meta']['arm'],bin=y['meta']['bin'])
        assert d==o,(q,old,'differ');c[a]=c.get(a,0)+1
    specs(I,'bd47a','step147',w);print('this builder on N4 = the specs on file of steps 140 / 144, all fields:',c,'parts PASS')
def check(n):
    import numpy as np;f=lambda q:dict(np.load(E+q[1:]+'.jsonl.j107.npz').items());d=json.load(open(R+n+'.json'));q=f(n if n[0]=='b' else 'b'+n);k=X.check(q,d);t=''
    if n.startswith('bd47aJS_') and os.path.exists(E+n[1:].replace('JS','K')+'.jsonl.j107.npz'):
        z=f(n.replace('JS','K'));h=0
        for r,x in enumerate(d['rows']):
            p=len(x['prompt_ids']);i=z['rids'].tolist().index(x['rid'].replace('_47aJS','_47aK'));s=slice(p+1,min(int(q['last'][r]),int(z['last'][i]))+1);c=int(q['state'][r]);w=np.arange(s.start,s.stop);assert z['plen'][i]==p and z['M'][i]==x['meta']['M'] and (q['pw'][r,s]==z['pw'][i,s]).all() and (q['ledger'][r,s]-z['ledger'][i,s]==np.where((c<0)|(w<c),UB-PB,0)).all(),(x['rid'],'against arm K as run');h+=len(w)
        t=f'; against K as it ran, {h} common tokens: same widths, bytes + {UB-PB} before the conversion, equal after it'
    print(n,f'bytes, widths and the conversion of the state equal the formula at every token ({k}), never over the limit PASS'+t)
def end(a):
    o=[];N=0;TE=M.K.K7.TE;S=sorted(glob.glob(R+f'bd47{a}_[0-9][0-9].json'));assert S and a[1:] in KIND
    for f in S:
        n=os.path.basename(f)[:-5];d=json.load(open(f));h_=E+n[1:]+'.jsonl';open(h_+'.info.json');Y={x['rid']:x for x in d['rows']};Z={r['rid']:r for r in M.K.K7.slim(h_)};assert set(Z)==set(Y)
        for g,x in Y.items():
            h=list(Z[g]['gen']);N+=1;assert Z[g]['stopped'] or len(h)==x['n_end']
            if not Z[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    print(a,len(o),'of',N,'ended inside the thinking')
    if o: json.dump(dict(X.head() if a!='aK' else X.hx,rows=o),open(R+f'e35_d47{a}.json','w'))
def grade(a):
    f='grade140.py';s=open(os.path.join(HERE,f)).read();assert a[1:] in KIND
    for x,y in(("f'bd40{a}_","f'bd47{a}_"),("N='d40'+a","N='d47'+a")): assert s.count(x)==1,x;s=s.replace(x,y)
    s=s.replace('mk140.py end','mk147.py end').replace('run140.sh','run147.sh');sys.argv=[f,a];sys.modules['mk140']=M;exec(compile(s,f,'exec'),dict(__name__='__main__',__file__=os.path.join(HERE,f)))
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        bad=0
        for n in v:
            try: check(n)
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
        sys.exit(bad)
    dict(go=go,same=same,end=end,grade=grade)[w](*v)

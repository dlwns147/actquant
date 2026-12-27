"""as161.py (host or container): step 161, the modules of steps 157b / 158 / 159 with OUR OWN last widths A2 (cmp2 A2, first stage U8 + U8a, extra loss A2F: arm JKA, mk149.py) in place of HX1017. Nothing is edited: each module's text is read, the names below are changed (each must occur the told number of times), and it runs in this process under its own name
  as161.py forks158 spec|units|test            f161_00..16, forks161.json: texts, halves, events, KV pairs, seed of f158; state groups by the same rule on A2's bytes
  as161.py price159 fit|test DIR|synth DIR     -> price161.npz (here) and E-0194/price161.npz        as161.py solve158 ..   as161.py exch158 ..
  as161.py mk159 go|smoke|check|same|end|grade    main specs bd61bG (GRAD-A), bd61bL (JLg-A), bd61bT_00; s161, s161o; tab161.json; split_d61b.jsonl. Rows = bd49bJA_00..07 (JKA) with another arm and a table
  as161.py wid | cspec                          wid161.json; c161 (CPU test)
  as161.py check SPEC..                         mk158's check (f161) or mk159's (s161, bd61) + the extra loss of every head against the row's own tokens
Bytes: end state 6,998,368 (A2, 512 more than HX1017, charged). Caps = JKA's = those of step 159"""
import json,os,sys,types
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
PB=6998368;HEAD=dict(plan='U8',cmp='U8a',ub=14598240,plan2='A2',cmp2='A2',pb=PB,mode='gen',kv2='signed',cvt='slope')
P=dict(
 mk157=[("j=j or KIND[a],M=","res='A2F',gate=1,j=j or KIND[a],M=",1)],
 mk158=[("'wid158.json')))['HX1017']","'wid161.json')))['A2']",1)],
 forks158=[("'E-0194/bits130.npz')['HX']","'E-0194/bits130.npz')['A2']",1),("'forks158.json'","'forks161.json'",1),("f158_{","f161_{",3),("==750 and","==sum(w!=8 for w in U['width']) and",1)],
 price159=[("f158_*.json","f161_*.json",2),("'price159.npz'","'price161.npz'",1),("D+'price158.npz'","D+'price161.npz'",1)],
 solve158=[],exch158=[],
 mk159=[("44bJK","49bJA",None),("d59","d61",None),("_59b","_61b",None),("s159","s161",None),("c159","c161g",None),("tab159","tab161",None),("step159","step161",None),("smoke159","smoke161",None),("forks158.json","forks161.json",1),("price158.npz","price161.npz",None)])
def load(n):
    """module n of step 157b to 159 for A2"""
    if n not in P: return __import__(n)
    m=sys.modules.get(n)
    if m is not None: assert getattr(m,'A2_161',0),(n,'was imported before as161');return m
    if 'mk144' not in sys.modules or not hasattr(sys.modules['mk144'],'A2_161'):
        assert not {'mk148','mk152'}&set(sys.modules);import mk144 as Z;Z.PB=Z.Y.PB=PB;Z.head=lambda *_:dict(HEAD);Z.A2_161=1      # M.cap (mk140.py) keeps its own bytes: caps do not move
    f=os.path.join(HERE,n+'.py');s=open(f).read()
    for a,b,k in P[n]: c=s.count(a);assert c==k if k else c>0,(n,a,c);s=s.replace(a,b)
    for q in dict(mk158=('mk157',),forks158=('mk157','mk158'),price159=('forks158',),solve158=('forks158','price159','mk158'),exch158=('forks158','price159','solve158','mk158'),mk159=('mk158','forks158','price159','solve158') if NUM else ('mk158',)).get(n,()): load(q)
    m=types.ModuleType(n);m.__file__=f;m.A2_161=1;m.SRC=s;sys.modules[n]=m;exec(compile(s,n+'(A2)','exec'),m.__dict__);return m
try: import scipy.optimize;NUM=True      # the grader's container may lack it
except Exception: NUM=False
def main(n,v):
    """module n as a program: its own last block"""
    m=load(n);s=m.SRC;i=s.rindex("if __name__=='__main__':");sys.argv=[n+'.py']+v;m.__dict__['__name__']='__main__'
    try: exec(compile('\n'*s[:i].count('\n')+s[i:],n+'(A2)','exec'),m.__dict__)
    finally: m.__dict__['__name__']=n
def loss(n,G=None):
    """OUT.loss.npz: writes under the extra loss, [store, row, layer, head] = from the row's tokens and the table: on before the write of its own first </think>, in the store the head is in"""
    import numpy as np;M8=load('mk158');K=M8.Z.K;d=M8.rd(n);o=M8.E+(n[1:] if n[0]=='b' else n)+'.jsonl';l=dict(np.load(o+'.loss.npz').items());ct=np.load(o+'.s158.npz')['ct'];G=G or {r['rid']:r for r in K.K7.slim(o)};TE=K.K7.TE;c=t=0;assert (l['want']==l['acc']).all() and l['rids'].tolist()==[x['rid'] for x in d['rows']] and all(d[k]==v for k,v in HEAD.items())
    for r,x in enumerate(d['rows']):
        g=list(G[x['rid']]['gen']);p=len(x['prompt_ids']);assert l['res'][r]==x['meta']['res']=='A2F' and x['meta']['gate']==1;y=g.index(TE)+1 if TE in g[:-1] else -1;on=(y if y>0 else len(g))-1;a=np.where(ct[r]<0,on,np.minimum(on,ct[r]-p));assert int(l['off'][r])==y and (l['want'][0,r]==a).all() and (l['want'][1,r]==on-a).all(),(x['rid'],'extra loss',int(l['off'][r]),y);c+=y>0;t+=on
    print(f"{n} extra loss A2F on in all {t} writes before a row's own </think>, off after it in {c} of {len(d['rows'])} rows; split between the stores head by head as the table says PASS")
def cspec():
    """c161 = c158's table rows (mk158.smoke: JK JL JS G8 OO F1 F0, R) for A2, one text of 1,800 tokens with </think> put at written token 900 (CPU stubs only: the text is not read)"""
    M8=load('mk158');x=dict(M8.MK.texts()[1]);TE=M8.Z.K.K7.TE;h=x['prompt_ids']+x['hist'];x.update(prompt_ids=h[:300],hist=h[300:]);x['hist'][899]=TE;M8.put('c161',M8.smoke(x))
def check(N):
    bad=0
    for n in N:
        try:
            if n.startswith('f161'): load('mk158').check(n)
            else: load('mk159').check(n);n[:4]=='bd61' and load('mk159').told(n)
            loss(n)
        except (AssertionError,FileNotFoundError) as e: print(n,'CHECK FAIL',str(e)[:600]);bad=1
    sys.exit(bad)
if __name__=='__main__':
    w,*v=sys.argv[1:];sys.modules['as161']=sys.modules['__main__']
    if w=='wid':
        import numpy as np;a=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/bits130.npz')['A2'].astype(int).tolist();json.dump(dict(A2=a),open(os.path.join(HERE,'wid161.json'),'w'));print({k:a.count(k) for k in sorted(set(a))})
    elif w=='check': check(v)
    elif w=='cspec': cspec()
    else: main(w[:-3] if w.endswith('.py') else w,v)

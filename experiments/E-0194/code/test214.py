"""test214.py [out dir, default /tmp/test214] (container, CPU, about 10 min; no GPU): joint214.py + refill214.py + ledger214.py, with test184.py's harness (its text read at run time, not edited: real driver text, refill loop, ledger, KV store, checks; stub model and layer steps)
  dry    s179a and one real accuracy spec a class and mean, BF16 and packed text, up to the first call of the engine: head, plan and rows are taken by the driver
  same   the harness' 12 PM-KVQ rows in 3 slots, arm N (state 8 bit) and arm A (plan G79g4, caps lower by the state's difference): tokens, step records, KV widths and stored KV after every block the same, ledger lower by exactly the state's difference at every token; both = the formula (ledger214.py check; mk179.py check for N). So the state's bytes enter the ledger alone, the KV side is N's
  step   the state step of joint214's text = that of arm G's driver (joint179f.py), character for character
NOT covered: compiled kernels, captured graph, real prompt pass, memory, the packed store at work: smokes s179a, s179ka (k214.sh)"""
import os,sys,json,subprocess
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F2=os.path.join(HERE,'test184.py');_t=open(F2).read();E4='/SSD/actquant_rloop/E-0194/'
for _a,_b in(("import refill184 as M","import refill214 as M"),("HD=dict(n=","HD=dict(a=dict(driver='joint214',cmp='NONE',codec='nearest'),n="),("if __name__=='__main__':\n    m=sys.argv[1:] or ['n','m']","if __name__=='never':\n    m=0")): assert _t.count(_a)==1,('test184.py has changed',_a);_t=_t.replace(_a,_b)
_me=__file__;exec(compile(_t,F2,'exec'),globals());__file__=_me
PT.update({f'G79g{b}':f'{E4}G79g{b}.pt' for b in(4,5,6)});_spec=spec;import ledger214 as L;BY=lambda b:96+sum(L.c(int(v)) for v in json.load(open(HERE+'/wid214.json'))[f'G79g{b}'])
def load(S):      # arm N by its own refill184.py, arm A by refill214.py
    import importlib;M=importlib.import_module('refill184' if S['driver']=='joint184' else 'refill214');d=S['driver'];M.RF.driver=d;M.plan(S);t,F=M.text(d)
    if os.environ.get('T184_PACK'): import pkv179k;t=pkv179k.adapt(t)
    g=vars(M);g.update(__name__='refill214_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g);return M,g
def spec14(a):
    S=_spec('n',3)
    if a=='a':
        S.update(HD['a'],plan='G79g4',pb=BY(4),ledger_state=BY(4),real=BY(4))
        for x in S['rows']: x['meta'].update(plan='G79g4',state=BY(4),M=x['meta']['M']+BY(4)-L.UB)
    return S
def main14(D):
    import numpy as np;os.makedirs(D,exist_ok=True);fail=0;SPD='/SSD/actquant_rloop/E-0191/specs/';me=[sys.executable,'-u',HERE+'/test214.py'];V=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');V.pop('RF_SAVE',None);J=[]
    for a in 'na':
        json.dump(spec14(a),open(f'{D}/{a}.json','w'));J.append((a,subprocess.Popen(me+['one',a,f'{D}/{a}.json',f'{D}/{a}.jsonl'],stdout=open(f'{D}/{a}.log','w'),stderr=subprocess.STDOUT,env=V)))
    for n in('s179a','q179a60A0','q179b50H1','q179c50I0'):
        for p in('','1'):
            q=subprocess.run(me+['dry1',SPD+n+'.json'],capture_output=True,text=True,env=dict(V,T184_PACK=p));ok=q.returncode==0 and 'PASS' in q.stdout;fail+=not ok;print('[test214] dry',n,'packed' if p else 'BF16','PASS' if ok else 'FAIL '+(q.stdout+q.stderr)[-1500:],flush=True)
    for a,q in J:
        if q.wait(): fail+=1;print('[test214] FAIL',a,'\n'+'\n'.join(l[:900] for l in open(f'{D}/{a}.log').read().splitlines()[-14:]),flush=True)
    if fail: sys.exit('[test214] FAIL')
    L.check(D+'/a.json',D+'/a.jsonl');L.check(D+'/n.json',D+'/n.jsonl');K.check(D+'/n.json',D+'/n.jsonl')
    p,q=(np.load(f'{D}/{a}.jsonl.j107.npz') for a in 'na');X,Y=([json.loads(l) for l in open(f'{D}/{a}.jsonl')] for a in 'na');u,v=(json.load(open(f'{D}/{a}.jsonl.dig.json')) for a in 'na');on=p['ledger']>0;bad=[n for n in('pw','last','n2','plen') if not np.array_equal(p[n],q[n])]+[x['rid'] for x,y in zip(X,Y) if x['gen']!=y['gen'] or x['st']!=y['st']]+[n for n in set(u)|set(v) if u[n][1]!=v[n][1]]
    if not (np.array_equal(on,q['ledger']>0) and (p['ledger'][on].astype(int)-q['ledger'][on].astype(int)==L.UB-BY(4)).all()): bad.append('ledger')
    print(f"[test214] arm A against arm N: tokens, records, KV widths at {int(on.sum())} row-tokens, stored KV at {len(u)} block ends the same, ledger lower by {L.UB-BY(4):,} B at each:",'PASS' if not bad else f'FAIL {bad[:6]}',flush=True)
    import joint214,joint179f;f=lambda t:t[t.index('def step_near('):t.index('def xl_layer(')];s,g=joint214.text()[0],joint179f.text()[0];same_=f(s)==f(g) and all(t.count('d170.DM=0;C.CO[:]=0;BN.ls126.step_ls=step_near')==1 for t in(s,g));print('[test214] state step = arm G\'s:','PASS' if same_ else 'FAIL');print('[test214]','ALL PASS' if not bad and same_ else 'FAIL');sys.exit(bool(bad) or not same_)
if __name__=='__main__':
    m=sys.argv[1:]
    if m and m[0]=='one': one(*m[1:4])
    elif m and m[0]=='dry1': dry9(m[1])
    else: main14(m[0] if m else '/tmp/test214')

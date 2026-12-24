"""final194.py: final texts of an arm and their grades. grade(NAME, THINK chunks, [replacement files]) : rows of the free run, replaced by their continuation (end rule, or the answers of the real switch), graded by score169.py -> b/results/pu_NAME_{task}.jsonl. Every row not replaced must be a text cut at the cap or (static arms) one that closed itself"""
import json,os,subprocess,sys
B='/SSD/actquant_rloop';od=f'{B}/E-0194/b/results';TE=248069;J=lambda f:map(json.loads,open(f))
def slim(f):
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
def grade(name,chunks,repl,static,n):
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');G={};R={}
    for c in chunks:
        assert os.path.exists(f'{B}/E-0194/b/{c}.jsonl.info.json'),c
        for r in slim(f'{B}/E-0194/b/{c}.jsonl'): assert r['group'] not in G;G[r['group']]=r
    for c in repl:
        assert os.path.exists(f'{B}/E-0194/b/{c}.jsonl.info.json'),c
        for r in slim(f'{B}/E-0194/b/{c}.jsonl'): assert r['group'] not in R;R[r['group']]=r
    assert len(G)==n and set(R)<=set(G),(len(G),len(R));W={'math':[],'zebra':[]};cut=0
    for k,r in sorted(G.items()):
        early=r['stopped'] and TE not in r['gen']
        if k in R:
            q=R[k];g=q['gen'];h=r['gen'];t=h.index(TE)+1 if TE in h else len(h);assert g[t-1]==TE and g[:t-1]==h[:t-1] and q['meta']['item']==r['meta']['item'] and (early or not static),k
        else:
            q=r;assert not early and (static or not (TE in r['gen'] and r['gen'].index(TE)<16383)),k;g=r['gen']
        cut+=not q['stopped'];m=r['meta'];W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=name,seed=r['seed'],id=k,idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False)))
    for t,w in W.items():
        if not w: continue
        with open(f'{od}/rows_{name}_{t}.jsonl','w') as h: h.writelines(json.dumps(x)+'\n' for x in w)
        subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',f'{od}/rows_{name}_{t}.jsonl','--task',t,'--out',f'{od}/pu_{name}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
    print(name,len(G),'texts, replaced',len(R),'not stopped',cut,flush=True)
def get(name,d=od):
    U={}
    for s in('','_e35'):
        for t in('math','zebra'):
            f=f'{od if s else d}/pu_{name}_{t}{s}.jsonl'
            if os.path.exists(f): U.update({u['id']:(100.*(u['value']>0),100.*bool(u['hit_cap']),100.*(u['value']<=0 and not u['hit_cap']),t) for u in J(f)})
    return U

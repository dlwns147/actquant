"""box194.py bench|dev: steps 1b (E-0193 d_ texts, score169) and 1c (g_ texts, acc191 right()): the first box after the opened '\\boxed{' against the gold. Text graded = '\\boxed{' + first balanced content + '}' (nothing after it counts)"""
import json,os,sys,subprocess,numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';J=lambda f:[json.loads(l) for l in open(f)];mode=sys.argv[1]
def box(T,g,t_b):
    s=T.decode(g[t_b:],skip_special_tokens=True);d=1
    for i,c in enumerate(s):
        if c in '{}' and s[max(0,i-1)]!='\\':
            d+=1 if c=='{' else -1
            if d==0: return s[:i],True
    return s,False
if mode=='bench':
    E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16')
    for a in('F3','RSR'):
        if not os.path.exists(f'{E}/out/b_{a}.jsonl.info.json') and not os.path.exists(f'{E}/out/b_{a}.jsonl'): continue
        S={x['rid']:x for x in json.load(open(f'{E}/specs/b_{a}.json'))['rows']};R=J(f'{E}/out/b_{a}.jsonl');O={r['id']:r for r in J(f'{E}/res/rows_dc{a}_math.jsonl')};fn=f'{E}/res/rows_db{a}_math.jsonl';nb=0;h=open(fn,'w');BX={}
        for r in R:
            t=S[r['rid']]['t_b'];assert r['gen'][:t]==S[r['rid']]['hist'];b,c=box(T,r['gen'],t);nb+=not c;BX[r['rid']]=b;o=dict(O[r['rid']]);o.update(arm='db'+a,text='</think>\n\n$$\n\\boxed{'+b+'}\n$$',hit_cap=False);o['gen_ids']=T.encode(o['text'],add_special_tokens=False)+[T.convert_tokens_to_ids('<|im_end|>')];assert 248069 in o['gen_ids'];o['n_tokens']=len(o['gen_ids']);h.write(json.dumps(o)+'\n');z=dict(o,id='GOLD_'+o['id'],gen_ids=T.encode('</think>\n\n$$\n\\boxed{'+str(o['gold'])+'}\n$$',add_special_tokens=False)+[T.convert_tokens_to_ids('<|im_end|>')]);h.write(json.dumps(z)+'\n')
        h.close();subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','math','--out',f'{E}/res/pu_db{a}_math.jsonl'],stdout=subprocess.DEVNULL,check=True)
        rd=lambda n:{u['id']:float(u['value'])>0 for u in J(f'{E}/res/pu_{n}_math.jsonl')};n,c,b=rd('dn'+a),rd('dc'+a),rd('db'+a);gg=[v for i,v in b.items() if i.startswith('GOLD_')];b={i:v for i,v in b.items() if not i.startswith('GOLD_')};print(a,'control, the gold itself in the box is graded right:',sum(gg),'of',len(gg));res=[i for i in b if c[i] and not n[i]]
        print(a,'texts',len(b),'boxes not closed in 64 tokens',nb,'| right: box',sum(b.values()),'forced close with room',sum(c[i] for i in b),'natural',sum(n[i] for i in b),'| RESCUED texts',len(res),'box right',sum(b[i] for i in res),round(100*np.mean([b[i] for i in res]),1),'%','| box right where forced close was wrong',sum(b[i] and not c[i] for i in b))
        print('   wrong boxes of rescued texts (box | gold):',[(BX[i][:40],str(O[i]['gold'])[:40]) for i in res if not b[i]][:12])
else:
    X=B+'/work/rloop/experiments';sys.argv=['x','0'];q=open(X+'/E-0191/code/acc191.py').read();exec(q[q.index('import json, os'):q.index("for a in ('EE'")]);F=dict(EX='out/d/EE_%d.jsonl',LUa='../E-0191/out/f/fLUa_%d.jsonl');V={};N={}
    from multiprocessing import Pool
    def nat(x):
        a,k=x;o={}
        for l in open(F[a]%k):
            r=json.loads(l);i=r['meta']['item']
            if i in G: o[r['group'],k]=100.*bool(248069 in r['gen'] and r['stopped'] and right(T.decode(r['gen'],skip_special_tokens=False).split('</think>')[-1],G[i]))
        return a,o
    with Pool(4) as p:
        for a,o in p.map(nat,[(a,k) for a in F for k in(0,1)]): N.setdefault(a,{}).update(o)
    for a in F:
        S={x['rid']:x for x in json.load(open(f'{B}/E-0191/specs/gb_{a}.json'))['rows']};V[a]=dict(N[a]);u=0;h=[]
        for r in J(f'{B}/E-0191/out/f/gb_{a}.jsonl'):
            x=S[r['rid']];assert r['gen'][:x['t_b']]==x['hist'];b,c=box(T,r['gen'],x['t_b']);u+=not c;ok=right('\\boxed{'+b+'}',G[r['meta']['item']]);V[a][r['group'],x['meta']['rep']]=100.*bool(ok);h.append(bool(ok))
        print(a,'boxes',len(h),'not closed',u,'right',sum(h),round(100*np.mean(h),1),'%')
    P=sorted({p for p,_ in V['EX']});B_=np.random.default_rng(0).integers(0,len(P),(4000,len(P)));m=lambda Z,a:np.array([np.mean([Z[a][p,k] for k in(0,1)]) for p in P]);ci=lambda x:[round(float(v),1) for v in (x.mean(),*np.percentile(x[B_].mean(1),[2.5,97.5]))]
    gc=[bool(right('\\boxed{'+str(v)+'}',v)) for v in G.values()];print('control, gold in the box graded right',sum(gc),'of',len(gc))
    print('prompts',len(P));print('natural',{a:round(m(N,a).mean(),1) for a in F},ci(m(N,'LUa')-m(N,'EX')));print('BOX    ',{a:round(m(V,a).mean(),1) for a in F},'LUa - EX',ci(m(V,'LUa')-m(V,'EX')))

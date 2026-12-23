"""score194h.py: step 1d. H(T) = share of 88 MATH items x 3 seeds right when the thinking is closed and the box opened at T cached tokens; a text ended (or boxed) before T keeps its natural score. First balanced box, score169; item bootstrap. Prints the frozen contrasts"""
import json,os,sys,subprocess,numpy as np
from multiprocessing import Pool
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';Tk=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');IM=Tk.convert_tokens_to_ids('<|im_end|>');TT=(0,2048,4096,8192,14336)
SRC=dict(RSR=('s2RSR_%02d','s2/RSR_%02d'),DBR=('s3DBR_%02d','s3/DBR_%02d'),F3=('jF3_%02d','j/F3_%02d'))
def box(s):
    d=1
    for i,c in enumerate(s):
        if c in '{}' and s[max(0,i-1)]!='\\':
            d+=1 if c=='{' else -1
            if d==0: return s[:i],True
    return s,False
def go(a):
    p,o=SRC[a];K={};rows=[];nb=0
    def add(i,m,g,stopped,n,sd): rows.append(dict(model='hybrid',bench='math',task='math',arm='h'+a,seed=sd,id=i,idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=not stopped,prompt_len=n,n_tokens=len(g),n_gen=len(g),text=''))
    for s,f,k in [(p%c,o%c,0) for c in range(8)]+[(f'm{a}_{k}',f'm/{a}_{k}',k) for k in(1,2)]:
        S={x['rid']:x for x in json.load(open(f'{B}/E-0190/specs/{s}.json'))['rows']}
        for l in open(f'{B}/E-0190/out/{f}.jsonl'):
            if '"math"' not in l: continue
            r=json.loads(l);x=S[r['rid']]
            if x['meta']['task']=='math': K[r['rid']]=(x['meta']['idx'],k);add(r['rid'],x['meta'],r['gen'],r['stopped'],len(x['prompt_ids']),x.get('seed',0))
    seen=set()
    for c in ('hi','x','0','1','2','3'):
        fs=f'{E}/specs/h_{a}_{c}.json'
        if not os.path.exists(fs): continue
        S={x['rid']:x for x in json.load(open(fs))['rows']};n=0
        for l in open(f'{E}/out/h_{a}_{c}.jsonl'):
            r=json.loads(l);x=S[r['rid']];t=x['t_b'];assert r['gen'][:t]==x['hist'];b,ok=box(Tk.decode(r['gen'][t:],skip_special_tokens=True));nb+=not ok;n+=1;q=(x['meta']['src'],x['meta']['T']);assert q not in seen;seen.add(q)
            add(f'{q[0]}|{q[1]}',x['meta'],Tk.encode('</think>\n\n$$\n\\boxed{'+b+'}\n$$',add_special_tokens=False)+[IM],True,len(x['prompt_ids']),x.get('seed',0))
        assert n==len(S),(a,c,n,len(S))
    fn=f'{E}/res/rows_h{a}_math.jsonl';open(fn,'w').write('\n'.join(json.dumps(r) for r in rows)+'\n');pu=f'{E}/res/pu_h{a}_math.jsonl'
    subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','math','--out',pu],stdout=subprocess.DEVNULL,check=True);v={u['id']:100.*(float(u['value'])>0) for u in map(json.loads,open(pu))}
    N={K[i]:v[i] for i in K};H={T:{K[i]:v.get(f'{i}|{T}',v[i]) for i in K} for T in TT};on={T:[(v[f'{i}|{T}'],v[i]) for i in K if f'{i}|{T}' in v] for T in TT};return a,N,H,on,nb,{K[i]:len(r['gen_ids']) for i,r in ((r['id'],r) for r in rows) if i in K}
if __name__=='__main__':
    A=[a for a in SRC if all(os.path.exists(f'{E}/out/h_{a}_{c}.jsonl.info.json') for c in ('hi','x','0','1','2','3') if os.path.exists(f'{E}/specs/h_{a}_{c}.json'))]
    with Pool(3) as p: R={a:z for a,*z in p.map(go,A)}
    I=sorted({i for i,_ in R[A[0]][0]});j=np.random.default_rng(0).integers(0,len(I),(10000,len(I)));m=lambda D:np.array([np.mean([D[i,k] for k in range(3)]) for i in I]);ci=lambda d:[round(float(x),1) for x in (d.mean(),*np.percentile(d[j].mean(1),[2.5,97.5]))]
    for a in A: N,H,on,nb,L=R[a];print(a,'natural',round(m(N).mean(),1),'H(T)',{T:round(m(H[T]).mean(),1) for T in TT},'boxes not closed',nb,'| boxes opened: n, right now, right in the end',{T:(len(on[T]),*(round(float(x),1) for x in np.mean(on[T],0))) for T in TT})
    for a,b in(('RSR','DBR'),('RSR','F3'),('DBR','F3')):
        if a in R and b in R: print(a,'-',b,'natural',ci(m(R[a][0])-m(R[b][0])),*[(T,ci(m(R[a][1][T])-m(R[b][1][T]))) for T in TT],'| mean 2,048-8,192',ci(np.mean([m(R[a][1][T])-m(R[b][1][T]) for T in TT[1:4]],0)))

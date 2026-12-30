"""readan322.py [ARM ..] (host): natural answers of mk322n.py (rule frozen there), written 12-31 06:35 before any output was read. Puzzles graded by score169.py as in read322a.py; not ended = wrong. U = gate322_nemo4b (seed 0) + an322_U (seed 1), BOTH cut at 12,288 tokens (p165: U was allowed 16,384). Grades kept in an322_ARM.score.json"""
import json,os,sys,subprocess,re,numpy as np,tokenizers
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';F='/login2-data/leesangjun/.ssh/origin.conf';M=12288;AR=sys.argv[1:] or ['U','J','G2','PF','P4','GS'];ld=lambda p:[json.loads(l) for l in open(D+p)]
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tokenizer.json');Q=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
IT=[r['id'] for r in json.load(open(D+'E-0191/specs/an322_J.json'))['rows']];meta={f"{r['meta']['task']}|{r['meta']['item']}":r['meta'] for r in json.load(open(D+'E-0191/specs/q179b50N0.json'))['rows']}
def rows(a):
    if a!='U': return {q['id']:(q['tokens'],q['ended'],q['reason']) for q in ld(f'E-0194/b/an322_{a}.jsonl')}
    o={}
    for z,p in((0,'gate322_nemo4b'),(1,'an322_U')):
        for q in ld(f'E-0194/b/{p}.jsonl'):
            k=f"{q['rid']}#{z}"
            if k in IT: e=q['stopped'] and len(q['gen'])<=M;o[k]=(q['gen'][:M],e,'eos' if e else 'max')
    return o
def grade(a,O):
    f=D+f'E-0194/b/an322_{a}.score.json'
    if os.path.exists(f): return json.load(open(f))
    w=[]
    for k,(g,e,_) in O.items():
        t=re.sub(r'<\|im_end\|>|<\|end_of_text\|>','',T.decode(g[:-1] if e else g,skip_special_tokens=False));t='</think>'+t if '</think>' not in t and '<think>' not in t and e else t;s=t+('<|im_end|>' if e else '');i=Q.encode(s,add_special_tokens=False).ids;m=meta[k.split('#')[0]];w.append(json.dumps(dict(model='hybrid',bench='zebra',task='zebra',arm=a,seed=0,id=k,idx=m['idx'],gold=m['gold'],gen_ids=i,hit_cap=not e,prompt_len=0,n_tokens=len(i),n_gen=len(i),text=s)))
    p=f'/dev/shm/aqrl_hyb/an322_{a}_z';E='/SSD/actquant_rloop/work/rloop/experiments';subprocess.run(['ssh','-F',F,'gs02-gs14',f'cat > {p}.jsonl'],input='\n'.join(w),text=True,check=True)
    c=f"cd {E}/E-0098 && source code/env.sh; export CUDA_VISIBLE_DEVICES= PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src:{E}/E-0128/code125; python3 {E}/E-0169/code/score169.py {p}.jsonl --task zebra --out {p}.out"
    r=subprocess.run(['ssh','-n','-F',F,'gs02-gs14',f"docker exec aqrl_e187 bash -c '{c}' && cat {p}.out"],capture_output=True,text=True);assert r.returncode==0,r.stderr[-1500:]
    R={q['id']:float(q['value']>0 and O[q['id']][1]) for q in map(json.loads,filter(lambda l:l[:1]=='{',r.stdout.split('\n')))};assert set(R)==set(O);json.dump(R,open(f,'x'));return R
Y={};L={}
for a in AR:
    O=rows(a);assert set(O)==set(IT),(a,len(O),len(IT));R=grade(a,O);Y[a]=np.array([R[k] for k in IT]);n=np.array([len(O[k][0]) for k in IT]);e=np.array([O[k][1] for k in IT]);L[a]=(n,e);print(f"{a:3s} right {100*Y[a].mean():5.1f} | ended {100*e.mean():5.1f} | right among ended {100*Y[a][e].mean():5.1f} | cut by full memory {100*np.mean([O[k][2]=='full' for k in IT]):5.1f}, by 12,288 {100*np.mean([O[k][2]=='max' for k in IT]):5.1f} | tokens median {np.median(n):.0f}")
ti=[k.split('#')[0] for k in IT];u=sorted(set(ti));ix=[[i for i,t in enumerate(ti) if t==x] for x in u];B=np.random.default_rng(0).integers(0,len(u),(20000,len(u)))
def d(y): m=np.array([y[i].mean() for i in ix]);b=m[B].mean(1);return '%+.1f [%.1f, %.1f]'%(100*m.mean(),*(100*np.percentile(b,[2.5,97.5])))
if 'J' in Y:
    for a in AR:
        if a!='J': print(f'J - {a}: {d(Y["J"]-Y[a])} | at the length {a} reached itself (J wrong if longer than {a} got, texts of {a} cut by memory): {d(Y["J"]*np.where(L[a][1],1,L["J"][0]<=L[a][0])-Y[a])}')
    r=[a for a in('PF','P4','GS') if a in Y]
    if len(r)==3: b=max(r,key=lambda a:Y[a].mean());print('FROZEN: best rival',b,d(Y['J']-Y[b]),'| lead over all three:',{a:d(Y['J']-Y[a]) for a in r})

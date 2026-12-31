"""readan328.py [ARM ..] (host): step 328, Falcon-H1R-7B answers (rule frozen in mk326.py; grading as in read322a.py; written 12-31 09:3x before any right rate was read). U = gate322_h1r7, cut at the class length. Grades kept in an328_ARM.score.json"""
import json,os,sys,subprocess,re,numpy as np,tokenizers
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';F='/login2-data/leesangjun/.ssh/origin.conf';AR=sys.argv[1:] or ['SP','G2','J','P4','P5','P6'];ld=lambda p:[json.loads(l) for l in open(D+p)];MX=dict(zebra=16384,kor=8192)
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');Q=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
SR={r['id']:r for r in json.load(open(D+f'E-0191/specs/an328_{AR[0]}.json'))['rows']};IT=list(SR);tk=lambda k:k.split('|')[0]
gold={'kor|'+q['id']:q['gold'] for q in ld('E-0194/b/ref306b_T1.jsonl')};meta={f"{r['meta']['task']}|{r['meta']['item']}":r['meta'] for r in json.load(open(D+'E-0191/specs/q179b50N0.json'))['rows']}
def grade(a,O):
    f=D+f'E-0194/b/an328_{a}.score.json'
    if os.path.exists(f): return json.load(open(f))
    tx={}
    for k,(g,e,_) in O.items(): t=re.sub(r'<\|im_end\|>|<\|end_of_text\|>','',T.decode(g[:-1] if e else g,skip_special_tokens=False));tx[k]='</think>'+t if '</think>' not in t and '<think>' not in t and e else t
    o=f'/login-scratch/claude-9112/s/745504671245/scratchpad/an328_{a}_kor';open(o+'.jsonl','w').write(''.join(json.dumps(dict(id=k,task='kor',level='logic',gold=gold[k],text=tx[k]))+'\n' for k in O if tk(k)=='kor'));subprocess.run(['bash','box306.sh',o+'.jsonl',o+'.json'],check=True,stdout=subprocess.DEVNULL)
    R={q['id']:float(q['value']>0 and O[q['id']][1]) for q in json.load(open(o+'.json'))};w=[]
    for k,(g,e,_) in O.items():
        if tk(k)=='zebra': s=tx[k]+('<|im_end|>' if e else '');i=Q.encode(s,add_special_tokens=False).ids;w.append(json.dumps(dict(model='hybrid',bench='zebra',task='zebra',arm=a,seed=0,id=k,idx=meta[k]['idx'],gold=meta[k]['gold'],gen_ids=i,hit_cap=not e,prompt_len=0,n_tokens=len(i),n_gen=len(i),text=s)))
    p=f'/dev/shm/aqrl_hyb/an328_{a}_z';E='/SSD/actquant_rloop/work/rloop/experiments';subprocess.run(['ssh','-F',F,'gs02-gs14',f'cat > {p}.jsonl'],input='\n'.join(w),text=True,check=True)
    c=f"cd {E}/E-0098 && source code/env.sh; export CUDA_VISIBLE_DEVICES= PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src:{E}/E-0128/code125; python3 {E}/E-0169/code/score169.py {p}.jsonl --task zebra --out {p}.out"
    r=subprocess.run(['ssh','-n','-F',F,'gs02-gs14',f"docker exec aqrl_e187 bash -c '{c}' && cat {p}.out"],capture_output=True,text=True);assert r.returncode==0,r.stderr[-1500:]
    R.update({q['id']:float(q['value']>0 and O[q['id']][1]) for q in map(json.loads,filter(lambda l:l[:1]=='{',r.stdout.split('\n')))});assert set(R)==set(O),(len(R),len(O));json.dump(R,open(f,'x'));return R
gs=json.load(open(D+'E-0194/b/gate322_h1r7.score.json'));Z={};L={};RE={}
U={q['rid']:q for q in ld('E-0194/b/gate322_h1r7.jsonl') if q['rid'] in SR};L['U']={k:(min(len(U[k]['gen']),MX[tk(k)]),U[k]['stopped'] and len(U[k]['gen'])<=MX[tk(k)],'max') for k in IT};Z['U']={k:float(gs[k]>0 and L['U'][k][1]) for k in IT}
for a in AR:
    O={q['id']:(q['tokens'],q['ended'],q['reason']) for q in ld(f'E-0194/b/an328_{a}.jsonl')};assert set(O)==set(IT),(a,len(O),len(IT));Z[a]=grade(a,O);L[a]={k:(len(g),e,w) for k,(g,e,w) in O.items()};RE[a]={r['id']:r['plan']['reach'] for r in json.load(open(D+f'E-0191/specs/an328_{a}.json'))['rows']}
rng=np.random.default_rng(0);AL=['U']+AR
def d(y): b=y[rng.integers(0,len(y),(20000,len(y)))].mean(1);return '%+.1f [%.1f, %.1f]'%(100*y.mean(),*(100*np.percentile(b,[2.5,97.5])))
import glob
CAL={r['rid'] for f in glob.glob(D+'E-0191/specs/pr328_h1r7_*.json') for r in json.load(open(f))['rows']}
for t,cal in(('zebra',1),('kor',1),('zebra',0),('kor',0)):
    I=[k for k in IT if tk(k)==t and (cal or k not in CAL)];print('without the calibration items' if not cal else 'all items');Y={a:np.array([Z[a][k] for k in I]) for a in AL};print(f'== {t}, {len(I)} items, class {MX[t]}')
    for a in AL: n=np.array([L[a][k][0] for k in I]);e=np.array([bool(L[a][k][1]) for k in I]);w=[L[a][k][2] for k in I];print(f"{a:3s} right {100*Y[a].mean():5.1f} | ended {100*e.mean():5.1f} | right among ended {100*Y[a][e].mean():5.1f} | cut by full memory {100*np.mean([x=='full' for x in w]):5.1f} | tokens median {np.median(n):.0f}")
    for a,b in(('SP','G2'),('SP','J'),('SP','P4'),('SP','P5'),('SP','P6'),('G2','P4'),('G2','P5'),('U','SP'),('U','P4'),('U','P5'),('U','P6')):
        if a in Y and b in Y: print(f'  {a} - {b}: {d(Y[a]-Y[b])}'+(f" | {a} wrong where longer than the reach of {b}: {d(np.array([Z[a][k]*(L[a][k][0]<=RE[b][k]) for k in I])-Y[b])}" if b in RE else ''))
    if all(a in Y for a in('P4','P5','P6')): b=max(('P4','P5','P6'),key=lambda a:Y[a].mean());m=100*(Y['U']-Y[b]).mean();print(f'FROZEN {t}: room U - {b} {m:.1f}','CLOSED for a score test' if m<3 else 'open',*(['| SP - G2',d(Y['SP']-Y['G2']),f'| SP - {b}',d(Y['SP']-Y[b])] if 'SP' in Y and 'G2' in Y else []))

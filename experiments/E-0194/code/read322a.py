"""read322a.py NAME DIR (host): step 322 a, grades the gate of an uncompressed model (rule frozen in mkgate322.py). Text decoded with the model's own tokenizer; counters grade269.one; KOR its own grader (box306.sh); maths, puzzles score169.py on gs14 (text put back into Qwen tokens, '</think>' put in front where a model does not think in tags). Not ended = wrong"""
import json,sys,subprocess,os,re,numpy as np,tokenizers,mk318c as S,grade269 as G
D=G.D;H='/data-store1/leesangjun/SSD/huggingface/';F='/login2-data/leesangjun/.ssh/origin.conf';n,d=sys.argv[1:3];T=tokenizers.Tokenizer.from_file(H+d+'/tokenizer.json');Q=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
X={r['rid']:r for r in json.load(open(D+f'E-0191/specs/{n}.json'))['rows']};O={q['rid']:q for q in map(json.loads,open(D+f'E-0194/b/{n}.jsonl'))};assert set(X)==set(O)
g=lambda q:q['gen'][:-1] if q['stopped'] else q['gen']
tx={k:re.sub(r'<\|im_end\|>|<\|end_of_text\|>','',T.decode(g(q),skip_special_tokens=False)) for k,q in O.items()};R={}
for i in range(100): k=f'cnt|{i}';R[k]=100*float((G.one(*S.gen(i),tx[k])[:,4]>0).mean())
closed=lambda k:tx[k] if '</think>' in tx[k] else '</think>'+tx[k] if '<think>' not in tx[k] and O[k]['stopped'] else tx[k]
gold={'kor|'+q['id']:q['gold'] for q in map(json.loads,open(D+'E-0194/b/ref306b_T1.jsonl'))};meta={f"{r['meta']['task']}|{r['meta']['item']}":r['meta'] for r in json.load(open(D+'E-0191/specs/q179b50N0.json'))['rows']};o=f'/login-scratch/claude-9112/s/745504671245/scratchpad/{n}'
with open(o+'_kor.jsonl','w') as f: [f.write(json.dumps(dict(id=k,task='kor',level='logic',gold=gold[k],text=closed(k)))+'\n') for k in X if X[k]['task']=='kor']
subprocess.run(['bash','box306.sh',o+'_kor.jsonl',o+'_kor.json'],check=True,stdout=subprocess.DEVNULL);R.update({q['id']:100*float(q['value']>0 and O[q['id']]['stopped']) for q in json.load(open(o+'_kor.json'))})
for t in('math','zebra'):
    w=[]
    for k in X:
        if X[k]['task']!=t: continue
        s=closed(k)+('<|im_end|>' if O[k]['stopped'] else '');ids=Q.encode(s,add_special_tokens=False).ids;w.append(json.dumps(dict(model='hybrid',bench=t,task=t,arm=n,seed=X[k]['seed'],id=k,idx=meta[k]['idx'],gold=meta[k]['gold'],gen_ids=ids,hit_cap=not O[k]['stopped'],prompt_len=0,n_tokens=len(ids),n_gen=len(ids),text=s)))
    p=f'/dev/shm/aqrl_hyb/{n}_{t}';E='/SSD/actquant_rloop/work/rloop/experiments';subprocess.run(['ssh','-F',F,'gs02-gs14',f'cat > {p}.jsonl'],input='\n'.join(w),text=True,check=True)
    c=f"cd {E}/E-0098 && source code/env.sh; export CUDA_VISIBLE_DEVICES= PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src:{E}/E-0128/code125; python3 {E}/E-0169/code/score169.py {p}.jsonl --task {t} --out {p}.out"
    r=subprocess.run(['ssh','-n','-F',F,'gs02-gs14',f"docker exec aqrl_e187 bash -c '{c}' && cat {p}.out"],capture_output=True,text=True);assert r.returncode==0,r.stderr[-1500:]
    for l in r.stdout.split('\n'):
        if l.startswith('{'): q=json.loads(l);R[q['id']]=100*float(q['value']>0)
assert set(R)==set(X),(len(R),len(X));ok=[]
for t in('cnt','kor','math','zebra'):
    K=[k for k in X if X[k]['task']==t];L=np.array([len(O[k]['gen']) for k in K]);e=100*np.mean([O[k]['stopped'] for k in K]);r=np.mean([R[k] for k in K]);ok.append((t,e>=85 and r>=40 and np.median(L)>=3000));print(f'{n} {t}: {len(K)} rows, right {r:.1f}, ended {e:.0f} %, tokens median {np.median(L):.0f} (10 % {np.percentile(L,10):.0f}, 90 % {np.percentile(L,90):.0f}), right among ended {np.mean([R[k] for k in K if O[k]["stopped"]]):.1f}')
print('GATE','PASS on '+', '.join(t for t,y in ok if y) if any(y for _,y in ok) else 'FAIL');json.dump(R,open(D+f'E-0194/b/{n}.score.json','w'))

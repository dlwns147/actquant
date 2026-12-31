"""mk392.py KEY HF_DIR write|read (host): step 392, gate of the i31 branch 'no fine price is needed on Qwen': WHICH form of the interleaved counters can the uncompressed Nemotron-3-Nano-4B (nemo4b) or Falcon-H1R-7B (h1r7) do? The 20-counter form gave 16 and 9.6 % of lines right. Same text, same 720 lines (length set by the task), K = 3, 6, 12 counters, 24 texts each, chat form of gate322_KEY's own counter prompts
FROZEN: the LARGEST K with >= 60 % of lines right and >= 95 % of texts ending is the task for the compressed arms on that model; none = that model is out for answers, told; no other K is tried"""
import json,sys,numpy as np,tokenizers,mk268 as M,grade269 as G
D=M.D;key,hf,mode=sys.argv[1:4];KS=(3,6,12);NI,N=24,720;src=open('mk268.py').read();src=src[src.index('def gen(i):'):src.index('def main()')];A='np.random.default_rng([268,i])';assert src.count(A)==1;F={}
for K in KS: ns=dict(np=np,N=N,K=K);exec(src.replace(A,f'np.random.default_rng([392,{K},i])'),ns);F[K]=(ns['gen'],ns['prompt'],ns['gold'])
T=tokenizers.Tokenizer.from_file(hf+'/tokenizer.json');n='gate392_'+key
if mode=='write':
    import mk318c as S;X=json.load(open(D+f'E-0191/specs/gate322_{key}.json'));r0=next(r for r in X['rows'] if r['task']=='cnt');t=T.decode(r0['prompt_ids'],skip_special_tokens=False);P0=S.ns['prompt'](*S.gen(r0['item'])) if 'prompt' in S.ns else None;i=t.index('There are 20 counters');j=t.index('stop after step 720.')+len('stop after step 720.');pre,suf=t[:i],t[j:];print(repr(pre[-200:]),repr(suf))
    assert T.encode(t,add_special_tokens=False).ids==r0['prompt_ids'],'decode / encode does not give the ids back';R=[]
    for K in KS:
        for i in range(NI): g,p,o=F[K];x=g(i);ids=T.encode(pre+p(*x)+suf,add_special_tokens=False).ids;L=len(T.encode(o(*x),add_special_tokens=False).ids);R.append(dict(rid=f'c{K}|{i}',task=f'c{K}',item=i,prompt_ids=ids,seed=3920000+100*K+i,max=int(1.25*L)))
        print(K,'prompt',len(ids),'gold tokens',L)
    json.dump(dict({k:v for k,v in X.items() if k!='rows'},rows=R),open(D+f'E-0191/specs/{n}.json','x'))
else:
    O={q['rid']:q for q in map(json.loads,open(D+f'E-0194/b/{n}.jsonl'))};assert len(O)==len(KS)*NI
    for K in KS:
        Y=np.stack([G.one(*F[K][0](i),T.decode(O[f'c{K}|{i}']['gen'])) for i in range(NI)]);r=Y[:,:,4]>0;print(f'{key} K {K}: lines right {100*r.mean():.1f} % by quarter',(100*r.reshape(NI,4,-1).mean((0,2))).round(1).tolist(),'| ended %.0f %%'%(100*np.mean([O[f"c{K}|{i}"]["stopped"] for i in range(NI)])),'| lines written %.1f %%'%(100*(Y[:,:,3]==0).mean()),'| recall slips a 100 written %.2f'%(100*(Y[:,:,0]>0).sum()/(Y[:,:,3]==0).sum()),'| tokens',int(np.mean([len(O[f"c{K}|{i}"]["gen"]) for i in range(NI)])))

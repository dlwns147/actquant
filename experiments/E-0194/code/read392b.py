"""read392b.py (host): mk392.py's reader with the line FORM widened before the same grader (grade269.one): '**', 'Step N.', 'Step N:', 'Step N' alone on the line before are the same line. Found 01-01 09:0x: Falcon-H1R writes all 720 lines as 'Step 12. K: 3 + 4 = 7', the old reader counted them as not written. Rule, bar and K of mk392.py unchanged. Also step 322's 20-counter gate"""
import json,re,sys,numpy as np,tokenizers,mk268 as M,grade269 as G
D=M.D;KS=(3,6,12);NI,N=24,720;src=open('mk268.py').read();src=src[src.index('def gen(i):'):src.index('def main()')];A='np.random.default_rng([268,i])';F={}
for K in KS: ns=dict(np=np,N=N,K=K);exec(src.replace(A,f'np.random.default_rng([392,{K},i])'),ns);F[K]=(ns['gen'],ns['prompt'],ns['gold'])
def form(t): t=t.replace('**','');t=re.sub(r'(?m)^\s*Step\s+(\d+)\s*[.:]?\s*\n+\s*(?=[A-Z]:)',r'\1. ',t);return re.sub(r'(?m)^\s*(?:Step\s+)?(\d+)\s*[.:]\s*(?=[A-Z]:)',r'\1. ',t)
def show(n,Y,e): r=Y[:,:,4]>0;w=Y[:,:,3]==0;print(f'{n}: lines right {100*r.mean():.1f} % by quarter',(100*r.reshape(len(Y),4,-1).mean((0,2))).round(1).tolist(),'| ended %.0f %% | lines written %.1f %% | recall slips a 100 written %.2f | texts with >= 60 %% right %d of %d'%(100*e,100*w.mean(),100*((Y[:,:,0]>0)&w).sum()/w.sum(),(r.mean(1)>=.6).sum(),len(Y)))
if __name__=='__main__':
    for key,hf in(('nemo4b','nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16'),('h1r7','tiiuae/Falcon-H1R-7B')):
        T=tokenizers.Tokenizer.from_file(f'/data-store1/leesangjun/SSD/huggingface/{hf}/tokenizer.json');O={q['rid']:q for q in map(json.loads,open(D+f'E-0194/b/gate392_{key}.jsonl'))}
        for K in KS:
            for f,t in((str,'old form'),(form,'WIDENED')): show(f'{key} K {K} {t}',np.stack([G.one(*F[K][0](i),f(T.decode(O[f'c{K}|{i}']['gen']))) for i in range(NI)]),np.mean([O[f'c{K}|{i}']['stopped'] for i in range(NI)]))

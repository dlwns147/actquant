"""score423.py IN OUT NAME.. (step 423, vLLM venv): log p of every token of a saved text under W4 ALONE (BF16 state and KV, the model's own pass), and log p(</think>) where it is among the top K. OUT/NAME.npz, same order as IN: lp (at i: token i given 0..i-1; 0 at the first), le (nan = not in the top K), lk (log p of the K-th). Full softmax at temperature 1, as the engine's st[:,0]."""
import os,sys,time,numpy as np
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn');K=20
def main():
    from vllm import LLM,SamplingParams
    I,O,*N=sys.argv[1:];llm=LLM(model='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=32768,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.6,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN',enable_prefix_caching=False,max_logprobs=K)
    TE=llm.get_tokenizer().convert_tokens_to_ids('</think>');sp=SamplingParams(temperature=1.0,max_tokens=1,prompt_logprobs=K,flat_logprobs=True,detokenize=False)
    for n in N:
        if os.path.exists(f'{O}/{n}.npz'): print('[s423] on file',n,flush=True);continue
        z=np.load(f'{I}/{n}.npz');m=z['p']+z['n'];c=np.r_[0,np.cumsum(m)];ids=z['ids'];lp=np.zeros(len(ids),np.float32);le=np.full(len(ids),np.nan,np.float32);lk=np.zeros(len(ids),np.float32);t=time.time();R=range(len(m)) if os.environ.get('SMOKE') is None else range(4)
        for b in range(0,len(R),32):
            J=list(R)[b:b+32];q=llm.generate([dict(prompt_token_ids=ids[c[j]:c[j+1]].tolist()) for j in J],[sp]*len(J),use_tqdm=False)
            for j,r in zip(J,q):
                F=r.prompt_logprobs;s=np.array(F.start_indices);e=np.array(F.end_indices);tok=np.array(F.token_ids);v=np.array(F.logprobs,np.float32);assert len(s)==m[j],(len(s),m[j])
                own=ids[c[j]:c[j+1]];pos=np.repeat(np.arange(len(s)),e-s);h=tok==own[pos];a=lp[c[j]:c[j+1]];a[pos[h]]=v[h];assert len(np.unique(pos[h]))==m[j]-1,'a token without its own log-prob'
                h=tok==TE;le[c[j]:c[j+1]][pos[h]]=v[h];w=np.full(len(s),np.inf,np.float32);np.minimum.at(w,pos[tok!=own[pos]],v[tok!=own[pos]]);lk[c[j]:c[j+1]]=w
        np.savez_compressed(f'{O}/{n}.part.npz',rid=z['rid'],p=z['p'],n=z['n'],lp=lp,le=le,lk=lk);os.replace(f'{O}/{n}.part.npz',f'{O}/{n}.npz');T=sum(int(m[j]) for j in R);print(f'[s423] {n}: {len(R)} texts {T} tokens {T/(time.time()-t):.0f} tok/s mean lp {lp[:c[len(R)]].mean():.4f}',flush=True)
    print('[s423] DONE',flush=True)
if __name__=='__main__': main()

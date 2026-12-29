"""need271.py (vLLM venv, Slurm): step 271, log p of every own token under the uncompressed model (W4 weights, BF16 state and KV): full = whole text; short = a fresh start at 128 (k - 1) for the tokens of block k, so 128 to 255 tokens of context (the span the deployed code keeps exact) -> E-0194/need271.npz: RID_full, RID_short [tokens - 1]"""
import json,os,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    import numpy as np;from vllm import LLM,SamplingParams
    A='/SSD/actquant_rloop/';O=A+'E-0194/need271.npz';assert not os.path.exists(O);T=json.load(open(A+'E-0191/specs/need271.json'));L=max(len(t['ids']) for t in T)
    llm=LLM(model=A+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=L+8,max_num_seqs=16,gpu_memory_utilization=.8,seed=0,enable_prefix_caching=False,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    def lp(P):
        o=[]
        for q,p in zip(llm.generate([dict(prompt_token_ids=p) for p in P],SamplingParams(max_tokens=1,temperature=0,prompt_logprobs=0)),P): z=q.prompt_logprobs;assert len(z)==len(p);o.append(np.array([z[i][p[i]].logprob for i in range(1,len(p))]))
        return o
    r={};t0=time.time()
    for t,f in zip(T,lp([t['ids'] for t in T])): r[t['rid']+'_full']=f
    W=[(j,k) for j,t in enumerate(T) for k in range(1,-(-len(t['ids'])//128))];S=lp([T[j]['ids'][128*(k-1):128*(k+1)] for j,k in W])
    for t in T: s=r[t['rid']+'_full'].copy();r[t['rid']+'_short']=s
    for (j,k),s in zip(W,S): n=len(s)-127;r[T[j]['rid']+'_short'][128*k-1:128*k-1+n]=s[127:]
    np.savez(O+'.tmp.npz',**r);os.replace(O+'.tmp.npz',O);print('[need271] DONE',len(T),'texts',len(W),'windows',f'{time.time()-t0:.0f} s',flush=True)
if __name__=='__main__': main()

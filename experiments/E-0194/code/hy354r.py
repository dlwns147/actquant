"""hy354.py (step 354; user 12-31 16:3x: K mean subtraction was added because the REAL packed cache was clearly worse than the fake one on Qwen2.5): where does the difference come from, and does our engine have it?
hy354.py MODEL NAME: plain transformers, BF16, one text of 4,096 tokens a row (2 rows); at every attention layer the q, K, V the attention receives (after RoPE). Last 64 queries against all keys. Attention OUTPUT against FP32 arithmetic on the same q and the same stored K, V (relative L2 error), and total variation of the attention weights:
 bf16 / fp16  scores q.K written in BF16 / FP16 BEFORE the scaling and the softmax (search/quant/kivi_utils/csrc/gemv_cuda.cu: outputs from_float_t; search/model/kivi_utils.py: residual part torch.matmul in the model's dtype)
 ..km         the same with K's mean over the prompt taken off each channel first (KIVICache.py:340)
 sdpa         F.scaled_dot_product_attention on the same tensors = the fake path
 32           scores kept in FP32 to the softmax = 0 by definition for unquantised K
Then K, V at 4 bit (KIVI min / max, 128): the same four, each against FP32 arithmetic on ITS OWN codes; and the code's own error (against exact K): plain, km, Hadamard; min and scale kept in BF16 against FP32 (mn32)
Also |mean of K| / range in a block, largest |q.K|"""
import sys,json,glob,torch,torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
M,NM=sys.argv[1:3];A='/SSD/actquant_rloop/';T0=AutoTokenizer.from_pretrained('/q35');tok=AutoTokenizer.from_pretrained(M)
R=[json.loads(l) for l in open(sorted(glob.glob(A+'E-0194/b/q179b50X0.jsonl')+glob.glob(A+'E-0194/b/q179b60X0.jsonl')+glob.glob(A+'E-0194/b/q179a60X*.jsonl'))[0])];R=sorted(R,key=lambda r:-len(r['gen']));tx=[tok(T0.decode(r['gen']),return_tensors='pt').input_ids[:,:4096] for r in R[:1]+R[5:6]]
try: m=AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False,device_map='cuda')
except TypeError: m=AutoModelForCausalLM.from_pretrained(M,torch_dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False,device_map='cuda')
m.eval();S={};BF=torch.bfloat16;old=AF['sdpa']
def had(n):
    h=torch.ones(1,1,device='cuda')
    while h.shape[0]<n: h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    return h/n**.5
def quant(x,ax,dt):      # x [B,h,T,D]; ax -2 K along tokens, -1 V along channels
    y=x.float();y=y.unflatten(ax,(-1,128));d=ax if ax==-1 else -2;mn,mx=y.amin(d,keepdim=True),y.amax(d,keepdim=True);mn=mn.to(dt).float();s=((mx-mn)/15).to(dt).float();c=((y-mn)/s.clamp_min(1e-10)).round().clamp(0,15);return (c*s+mn).flatten(-3 if d==-2 else -2,-2 if d==-2 else -1)
def att(q,k,v,sc,mode):
    a=q.float()@k.float().transpose(-1,-2);mx=a.abs().amax()
    if mode in(BF,torch.float16): a=a.to(mode).float()*sc
    else: a=a*sc
    p=a.softmax(-1);return p@v.float(),p,mx
def add(n,x): S.setdefault(n,[]).append(float(x))
def fn(mod,q,k,v,mask,scaling=None,**kw):
    sc=scaling if scaling is not None else q.shape[-1]**-.5
    if q.shape[2]>=4096:
        g=q.shape[1]//k.shape[1];Q=q[:,:,-64:].detach();e=128*(k.shape[2]//128)-64;Q=q[:,:,-64:].detach();rep=lambda z:z.repeat_interleave(g,1);k0,v0=k.detach().float()[:,:,:4096-128],v.detach().float()[:,:,:4096-128]      # all keys are older than the queries
        km=k0.mean(2,keepdim=True);blk=k0.unflatten(2,(-1,128));add('offset / range',(blk.mean(3).abs()/(blk.amax(3)-blk.amin(3)).clamp_min(1e-6)).max());add('offset / range median',(blk.mean(3).abs()/(blk.amax(3)-blk.amin(3)).clamp_min(1e-6)).median())
        H=had(k0.shape[-1]) if (k0.shape[-1]&(k0.shape[-1]-1))==0 else None;rel=lambda a,b:(a-b).norm()/b.norm()
        for nm,kk,vv in(('exact',k0,v0),('4 bit',quant(k0,-2,BF),quant(v0,-1,BF))):
            kkm=(k0-km).to(BF).float() if nm=='exact' else quant((k0-km).to(BF).float(),-2,BF)
            o,p,mx=att(Q,rep(kk),rep(vv),sc,None);om,pm,mm=att(Q,rep(kkm),rep(vv),sc,None)
            if nm=='exact': add('largest |q.K|',mx);add('largest |q.K| km',mm)
            for d,t in((BF,'bf16'),(torch.float16,'fp16')):
                x,y,_=att(Q,rep(kk),rep(vv),sc,d);add(f'{nm}: {t} out',rel(x,o));add(f'{nm}: {t} TV',(y-p).abs().sum(-1).mean()/2);x,y,_=att(Q,rep(kkm),rep(vv),sc,d);add(f'{nm}: {t} km out',rel(x,om));add(f'{nm}: {t} km TV',(y-pm).abs().sum(-1).mean()/2)
            add(f'{nm}: sdpa out',rel(F.scaled_dot_product_attention(Q,rep(kk).to(BF),rep(vv).to(BF),scale=sc).float(),att(Q,rep(kk).to(BF),rep(vv).to(BF),sc,None)[0]))
        oe,pe,_=att(Q,rep(k0),rep(v0),sc,None);c={'plain':quant(k0,-2,BF),'plain mn32':quant(k0,-2,torch.float32),'km':quant((k0-km).to(BF).float(),-2,BF)}
        if H is not None: r=(k0@H);c['rotated']=quant(r.to(BF).float(),-2,BF)@H.T;c['rotated mn32']=quant(r,-2,torch.float32)@H.T;c['rotated km']=quant(((k0-km)@H).to(BF).float(),-2,BF)@H.T
        for n,z in c.items(): add(f'code K 4 bit {n}: out error against exact K',rel(att(Q,rep(z),rep(v0),sc,None)[0],oe));add(f'code K 4 bit {n}: TV',(att(Q,rep(z),rep(v0),sc,None)[1]-pe).abs().sum(-1).mean()/2)
    return old(mod,q,k,v,mask,scaling=scaling,**kw)
AF['sdpa']=fn
with torch.no_grad():
    for x in tx: print('tokens',x.shape,flush=True);m(input_ids=x.cuda(),use_cache=False,logits_to_keep=1)
print('=====',NM,'layers x texts',len(S['offset / range']))
for n,v in S.items(): t=torch.tensor(v);print(f'{n:52} mean {t.mean():.4g}  median {t.median():.4g}  largest {t.max():.4g} (layer {int(t.argmax())%(len(v)//2)})')
print('[hy354] DONE')

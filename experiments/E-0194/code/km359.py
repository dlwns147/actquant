"""km359.py DTYPE KBITS (step 359; user 12-31 17:2x: the root cause of K mean subtraction and its cure; p175): the USER'S OWN packed cache and kernel on Qwen2.5-7B-Instruct, decode one token at a time on given text.
Imported and run, not copied: search/model/KIVICache.py (KIVIDynamicCache, KIVIFakeCache), search/model/kivi_utils.py (attention_forward -> forward_for_kivi_gemv), quant/kivi_utils (Triton packer, CUDA kernel built from csrc/). Only the glue in Qwen2's attention is ours (this transformers has other argument names).
Three switches, made by text replacement in memory (each asserted to be found once): KM the prompt mean is taken off K (as now) | not; S32 scores q.K leave the kernel, the residual product and the scaling in FP32 (kernel copy whose output type is float) | in the model's dtype (as now)
Arms: fake (KIVIFakeCache + SDPA, no centering) | real km (the user's present path) | real no km | real no km S32 | real km S32. 8 texts, prompt 2,048 tokens, 256 single steps. KL of each arm to fake and to nothing coded, NLL a token; largest |q.K| and the spacing of the dtype there."""
import sys,os,json,glob,types,torch,torch.nn.functional as F
DT={'bf16':torch.bfloat16,'fp16':torch.float16}[sys.argv[1]];KB=int(sys.argv[2]);W='/SSD/actquant_rloop/';SR='/usr_search';sys.path[:0]=[os.environ['K32'],SR]
class SW: km=True;s32=False;mx=0.
import kivi_gemv,kivi_gemv32
def src(mod,rep):
    f=mod.__file__;t=open(f).read()
    for a,b,n in rep: assert t.count(a)==n,(f,t.count(a),a);t=t.replace(a,b)
    mod.__dict__['SW']=SW;exec(compile(t,f,'exec'),mod.__dict__)
import model.KIVICache as KC
src(KC,[("self.km.append(key_states.mean(dim=2).unsqueeze(2))","self.km.append(key_states.mean(dim=2).unsqueeze(2)*(1. if SW.km else 0.))",2)])
import quant.kivi_utils.matmul as MM
import model.kivi_utils as KU
def k32(gs,q,qB,s,z,bits):      # the user's cuda_bmm_fA_qB_outer with the kernel copy that writes float
    import unittest.mock as m
    with m.patch.object(MM,'kivi_gemv',kivi_gemv32): return MM.cuda_bmm_fA_qB_outer(gs,q,qB,s,z,bits)
KU.k32=k32
src(KU,[("att_qkquant = cuda_bmm_fA_qB_outer(\n            kivi_config.k_group_size","att_qkquant = (k32 if SW.s32 else cuda_bmm_fA_qB_outer)(\n            kivi_config.k_group_size",1),
        ("att_qkfull = torch.matmul(query_states, repeat_kv(key_states_full, module.num_key_value_groups).transpose(2, 3))","U=(lambda x:x.float()) if SW.s32 else (lambda x:x);att_qkfull = torch.matmul(U(query_states), U(repeat_kv(key_states_full, module.num_key_value_groups)).transpose(2, 3));SW.mx=max(SW.mx,float(att_qkquant.float().abs().max()) if att_qkquant is not None else 0.)",1)])
from transformers import AutoTokenizer,AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
M='/hfm/Qwen/Qwen2.5-7B-Instruct';T0=AutoTokenizer.from_pretrained('/q35');tok=AutoTokenizer.from_pretrained(M);NP,ND=2048,256
R=[json.loads(l) for l in open(sorted(glob.glob(W+'E-0194/b/q179b50X0.jsonl')+glob.glob(W+'E-0194/b/q179b60X0.jsonl')+glob.glob(W+'E-0194/b/q179a60X*.jsonl'))[0])];R=sorted(R,key=lambda r:-len(r['gen']))[:40:5];X=[tok(T0.decode(r['gen']),return_tensors='pt').input_ids[:,:NP+ND+1].cuda() for r in R];assert all(x.shape[1]==NP+ND+1 for x in X)
m=AutoModelForCausalLM.from_pretrained(M,dtype=DT,attn_implementation='sdpa',device_map='cuda').eval();N=m.config.num_hidden_layers
class C: cache=None
def fwd(self,hidden_states,position_embeddings,attention_mask=None,**kw):
    b,t,_=hidden_states.shape;q,k,v=(p(hidden_states).view(b,t,-1,self.head_dim).transpose(1,2) for p in(self.q_proj,self.k_proj,self.v_proj));q,k=apply_rotary_pos_emb(q,k,*position_embeddings)
    pre,att=False,KU.ALL_ATTENTION_FUNCTIONS['sdpa'];c=C.cache;mask=None
    k,v=c.update(k,v,self.layer_idx,{});pre,att=KU.attention_forward(self,c)
    o,w=att(self,q,k,v,mask,dropout=0.,scaling=self.scaling,past_key_value=c);KU.lazy_update(self,pre,c);return self.o_proj(o.reshape(b,t,-1).contiguous()),None
for l in m.model.layers: l.self_attn.forward=types.MethodType(fwd,l.self_attn)
def run(x,pack,km,s32,bits):
    SW.km,SW.s32,SW.mx=km,s32,0.;g=KC.KIVICacheConfig(k_bits=[bits]*N,v_bits=[bits]*N,k_group_size=[128]*N,v_group_size=[128]*N,k_quant_scheme='channel',v_quant_scheme='token',residual_length=128,packing=pack);m.config.kivi_config=g;C.cache=(KC.KIVIDynamicCache if pack else KC.KIVIFakeCache)(g);C.cache._seen_tokens=0;L=[]
    with torch.no_grad():
        m(input_ids=x[:,:NP],use_cache=False,logits_to_keep=1,position_ids=torch.arange(NP,device='cuda')[None])
        for i in range(NP,NP+ND): L.append(m(input_ids=x[:,i:i+1],use_cache=False,position_ids=torch.tensor([[i]],device='cuda')).logits[0,-1].float().log_softmax(-1))
    return torch.stack(L),SW.mx
class Full:      # nothing coded: the same steps, plain concatenation
    is_prefill=True;is_stride=False
    def __init__(s): s.k={};s.v={}
    def update(s,k,v,l,kw): s.is_prefill=l not in s.k if l==0 else s.is_prefill;s.k[l]=torch.cat([s.k[l],k],2) if l in s.k else k;s.v[l]=torch.cat([s.v[l],v],2) if l in s.v else v;return s.k[l],s.v[l]
    def lazy_update(s,l): pass
def full(x):
    m.config.kivi_config.packing=False;C.cache=Full();L=[]
    with torch.no_grad():
        m(input_ids=x[:,:NP],use_cache=False,logits_to_keep=1,position_ids=torch.arange(NP,device='cuda')[None])
        for i in range(NP,NP+ND): L.append(m(input_ids=x[:,i:i+1],use_cache=False,position_ids=torch.tensor([[i]],device='cuda')).logits[0,-1].float().log_softmax(-1))
    return torch.stack(L)
A={'fake':(False,False,False),'real km (now)':(True,True,False),'real no km':(True,False,False),'real no km S32':(True,False,True),'real km S32':(True,True,True)};out={}
kl=lambda p,q:float((p.exp()*(p-q)).sum(-1).mean())
for i,x in enumerate(X):
    y=x[0,NP+1:];r={n:run(x,*a,KB) for n,a in A.items()};f=full(x)
    for n,(p,mx) in r.items():
        o=out.setdefault(n,[]);o.append((kl(r['fake'][0],p),kl(f,p),float(-p.gather(1,y[:,None]).mean()),float((p.argmax(-1)==r['fake'][0].argmax(-1)).float().mean()),mx))
    out.setdefault('nothing coded',[]).append((kl(r['fake'][0],f),0.,float(-f.gather(1,y[:,None]).mean()),float((f.argmax(-1)==r['fake'][0].argmax(-1)).float().mean()),0.));print('text',i,{n:[round(v,4) for v in o[-1][:3]] for n,o in out.items()},flush=True)
print(f'===== {sys.argv[1]} KV {KB} bit, {len(X)} texts x {ND} steps');print(f'{"arm":16} KL(fake|arm)  KL(exact|arm)  NLL    same top-1 as fake  largest |q.K|')
for n,o in out.items(): t=torch.tensor(o,dtype=torch.float64);print(f'{n:16} {t[:,0].mean():.5f}      {t[:,1].mean():.5f}        {t[:,2].mean():.4f}  {t[:,3].mean():.4f}              {t[:,4].max():.4g}  | KL to fake a text',[round(v,5) for v in t[:,0].tolist()])
json.dump(out,open(W+f'E-0194/b/km359_{sys.argv[1]}_{KB}.jsonl','w'));print('[km359] DONE')

"""chk368.py (container; step 368): is the forward pass of sens368.py the model's own? loss of 2 windows with positions x 1 and x 4, load report, K against V gradients"""
import os,sys,torch,time
import sens368 as S
from transformers import AutoModelForCausalLM,AutoTokenizer
A='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16';tok=AutoTokenizer.from_pretrained(A);dev=sys.argv[1]
m,info=AutoModelForCausalLM.from_pretrained(A,dtype=torch.bfloat16,device_map=dev,attn_implementation='sdpa',output_loading_info=True)
print(type(m).__name__,{k:(len(v),list(v)[:4]) for k,v in info.items() if v});c=m.config;c=getattr(c,'text_config',c);print(c.rope_parameters if hasattr(c,'rope_parameters') else '',c.max_position_embeddings,c._attn_implementation)
if dev=='meta' or len(sys.argv)>2 and sys.argv[2]=='load': sys.exit()
X=S.texts(tok,3);print(repr(tok.decode(X[0][1][:60])))
with torch.no_grad():
    for i,ids in X:
        x=torch.tensor([ids],device=dev);r=[]
        for e in(2048,4096,8192): r.append(round(float(m(input_ids=x,labels=x,position_ids=torch.arange(0,e,e//2048,device=dev)[None],use_cache=False).loss),3))
        for e in(2048,4096,8192): r.append(round(float(m(input_ids=x,labels=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(0,e,e//2048,device=dev)[None],use_cache=False).loss),3))
        r.append(round(float(m(input_ids=x,labels=x,use_cache=False).loss),3));print(i,'loss at positions x1 x2 x4, the same with a mask of ones, none given:',r,flush=True)

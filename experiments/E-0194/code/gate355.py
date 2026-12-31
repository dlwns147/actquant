"""gate355.py DIR (container, one card): the engine's prompt against the model's OWN code (transformers, nothing patched, same W4 weights) and against the user's quantizer (search/quant/kivi_utils/new_pack.py, copied beside as np355.py), on the prompts kivi355.py kept in DIR
 K, V      what the prompt left in the cache, every attention layer, against past_key_values
 attention output of the last prompt token
 state     exact state at the prompt's end, every recurrent layer, against past_key_values
 codes     stored K, V blocks against fake_quant of the same rotated values at the arm's own width
Bar: the model against itself, the prompt given in pieces of 128 through its own cache (floor); PASS = every layer within 3 x the floor's largest of that kind or .01; codes: relative difference <= 1e-3 (BF16 ends against FP32: told)"""
import sys,os,glob,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM
import np355 as NP
D=sys.argv[1];M=AutoModelForCausalLM.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16',dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda').eval();out={}
for m in M.modules():
    if type(m).__name__.endswith('Attention'): m.register_forward_hook(lambda m,a,k,o: None,with_kwargs=True);m.o_proj.register_forward_pre_hook(lambda p,a,i=m.layer_idx: out.__setitem__(i,a[0][:,-1:].detach().float().cpu()))
def run(ids,n):
    c=None
    for s in range(0,len(ids),n): o=M(input_ids=torch.tensor([ids[s:s+n]],device='cuda'),past_key_values=c,use_cache=True,logits_to_keep=1);c=o.past_key_values
    r={}
    for i,l in enumerate(c.layers):
        if getattr(l,'keys',None) is not None: r[f'K{i}'],r[f'V{i}']=l.keys.float().cpu(),l.values.float().cpu()
        x=getattr(l,'recurrent_states',None);x=list(x.values())[0] if isinstance(x,dict) and x else x
        if torch.is_tensor(x): r[f'S{i}']=x.float().cpu()
    for i in out: r[f'O{i}']=out[i].flatten()
    return r
rel=lambda a,b:float((a-b).norm()/b.norm().clamp_min(1e-30));bad=0
with torch.no_grad():
    for f in sorted(glob.glob(D+'/p*.pt')):
        z=torch.load(f);a=run(z['ids'],1<<20);b=run(z['ids'],128);e={}
        for q,(k,v,o) in ((q,x) for q,x in z['o'].items() if q[0]=='A'): i=int(q[1:]);e[f'K{i}'],e[f'V{i}'],e[f'O{i}']=k,v,o.flatten()
        for i,(x,y) in z['s'].items(): e[f'S{i}']=x
        print(f'{os.path.basename(f)}: {len(z["ids"])} tokens; layers K {sum(q[0]=="K" for q in e)}, state {sum(q[0]=="S" for q in e)} (model {sum(q[0]=="S" for q in a)})')
        if sum(q[0]=='S' for q in e)!=24 or sum(q[0]=='K' for q in e)!=8: bad+=1;print('  MISSING LAYERS: FAIL')
        for t in 'KVOS':
            fl=[rel(b[q],a[q]) for q in a if q[0]==t];d=[rel(e[q].reshape(a[q].shape),a[q]) for q in a if q[0]==t and q in e];lim=max(3*max(fl),.01);ok=bool(d) and max(d)<=lim;bad+=not ok;print(f'  {t}: engine against the model: median {sorted(d)[len(d)//2]:.4f} largest {max(d):.4f} | model against itself in pieces: largest {max(fl):.4f} | {"PASS" if ok else "FAIL"}')
        cs=[]
        for q,(X,Y,w,d,j) in ((q,x) for q,x in z['o'].items() if q[0]=='C'):
            r=q[-1];n=X.shape[1] if r=='K' else d
            s0=0 if j!='PMK' else 128 if r=='K' else 1      # PM-KVQ keeps token 0 exact and outside K's first group
            if n>s0: cs.append(rel(Y[:,s0:n],NP.fake_quant(X[None,:,s0:n].contiguous().clone(),128,int(w),'channel' if r=='K' else 'token')[0]))
        x=max(cs) if cs else 0;ok=x<=.01;bad+=not ok;print(f'  codes: {len(cs)} tensors against the user\'s fake_quant, largest relative difference {x:.5f} | {"PASS" if ok else "FAIL"}; state after its coding against exact: median {sorted(rel(y,x_) for x_,y in z["s"].values())[12]:.4f}')
print('[gate355]','FAIL' if bad else 'PASS')

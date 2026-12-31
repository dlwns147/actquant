"""gate355.py DIR (container, one card): the engine's prompt against the model's OWN code (transformers, nothing patched, same W4 weights) and against the user's quantizer (search/quant/kivi_utils/new_pack.py, copied beside as np355.py), on the prompts kivi355.py kept in DIR
 K, V      what the prompt left in the cache, every attention layer, against past_key_values
 attention output of the last prompt token
 state     exact state at the prompt's end, every recurrent layer, against past_key_values
 codes     stored K, V blocks against fake_quant of the same rotated values at the arm's own width
Bar: the model against itself, the prompt given in pieces of 128 through its own cache (floor); PASS = median and largest over the layers within 1.2 x the floor's (at least .005, .01). [Bar was 3 x the largest until 16:58: too loose, a state coded at 2 bit is only .075 from the exact one; tightened before the arms G and H were read]
Codes: the error to the exact values equal to that of the user's fake_quant within 1 %, and ours no farther from it in FP32 than its own BF16 form is (values on a rounding border go either way: .11 between the user's own two dtypes, .03 ours)"""
import sys,os,glob,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM
import np355 as NP
D=sys.argv[1];M=AutoModelForCausalLM.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16',dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda').eval();out={}
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
_o=AF['sdpa']
def see(m,*a,**k): y=_o(m,*a,**k);out[m.layer_idx]=y[0][:,-1:].detach().float().cpu();return y      # only looked at, nothing changed
AF['sdpa']=see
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
        rl=sorted(int(q[1:]) for q in a if q[0]=='S')      # the engine counts recurrent layers 0 .. 23, the model its layers 0 .. 31
        for i,(x,y) in z['s'].items(): e[f'S{rl[i]}']=x
        print(f'{os.path.basename(f)}: {len(z["ids"])} tokens; layers K {sum(q[0]=="K" for q in e)}, state {sum(q[0]=="S" for q in e)} (model {sum(q[0]=="S" for q in a)})')
        if sum(q[0]=='S' for q in e)!=24 or sum(q[0]=='K' for q in e)!=8: bad+=1;print('  MISSING LAYERS: FAIL')
        for t in 'KVOS':
            fl=[rel(b[q],a[q]) for q in a if q[0]==t];d=[rel(e[q].reshape(a[q].shape),a[q]) for q in a if q[0]==t and q in e];med=lambda z:sorted(z)[len(z)//2];ok=bool(d) and max(d)<=max(1.2*max(fl),.01) and med(d)<=max(1.2*med(fl),.005);bad+=not ok;print(f'  {t}: engine against the model: median {sorted(d)[len(d)//2]:.4f} largest {max(d):.4f} | model against itself in pieces: median {med(fl):.4f} largest {max(fl):.4f} | {"PASS" if ok else "FAIL"}')
        print(f'  state after its coding against exact: median {sorted(rel(y,x_) for x_,y in z["s"].values())[12]:.4f}')
cs=[]
for X,Y,r,w,first in torch.load(D+'/codes.pt'):
    s0=0 if not first else 128 if r=='K' else 1;n=X.shape[1]-(X.shape[1]%128 if r=='K' else 0);x=X[None,:,s0:n].contiguous();y=Y[None,:,s0:n];s='channel' if r=='K' else 'token'      # PM-KVQ: token 0 exact, outside K's first group
    a=NP.fake_quant(x.clone(),128,int(w),s);b=NP.fake_quant(x.to(torch.bfloat16),128,int(w),s).float();cs.append((rel(y,x)/rel(a,x),rel(y,a),rel(b,a),int(w)))
ok=len(cs)>=16 and all(abs(e-1)<=.01 and d<=f for e,d,f,_ in cs);bad+=not ok
print(f"codes: {len(cs)} tensors at {sorted({c[3] for c in cs})} bit against the user's fake_quant: error to the exact values, ours / theirs {min(c[0] for c in cs):.4f} to {max(c[0] for c in cs):.4f}; difference to their FP32 form at most {max(c[1] for c in cs):.4f}, their BF16 form to it {max(c[2] for c in cs):.4f} | {'PASS' if ok else 'FAIL'}" if cs else 'codes: none kept | FAIL')
print('[gate355]','FAIL' if bad else 'PASS')

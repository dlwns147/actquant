"""sens368.py OUT.json [N 512] (container, one GPU), step 368 item 2: PM-KVQ's sensitivity (2505.18610 Eq 4, 5; thu-nics/PM-KVQ c8a2bff allocation/sensitivity.py) of the 8 attention layers of Qwen3.5-4B W4 AWQ at 4, 3, 2 bit.
  s(layer, w) = mean over windows of mean |(Q_w(x) - x) dL/dx|, K and V apart, added by the allocator. L = the window's next-token loss, state exact, nothing rounded in the forward pass (as theirs)
AS THEIRS  2,048 tokens a window, N = 512, positions x 4 (0, 4, .. 8,188: effective length 8,192), K after RoPE, all tokens rounded (no exact window, no first token)
OURS       Q = the common code of all arms: basis D H (signs by win179.pattern, one draw a window, layer, role), min / max in groups of 128, K along 128 tokens of a channel, V along channels (theirs: both along channels), ref179.mm, ends BF16. Error and gradient are taken in that basis, where the rounding happens. Widths 4 3 2 (theirs 16 8 4 2 1)
           hooks: the sdpa call (K, V as the attention reads them), since Qwen3.5 has no RoPE module; test368.py holds measure() against their own function on a small Qwen2
TEXTS      WikiText-2 train (theirs RedPajama arXiv, not on our disks): the text the state plans of A H I were calibrated on (GGA cost, E-0128 calib152). No evaluation item: those are MATH train and zebra puzzles
PAIRS      'paper' = error and gradient of the SAME layer (Eq 5). 'code' = what the public code computes: states are listed in forward order, gradients in backward order, and zipped, so layer i's error meets layer 7 - i's gradient (shown by test368.py pair on their own function). Both are written; mk368.py takes 'paper'
OUT        {paper|code: {K|V: {w: [8]}}, n, ..}; OUT.npz: every window [n, pair, role, width, layer], loss"""
import os,sys,json,time,hashlib,glob,numpy as np,torch
H_=os.path.dirname(os.path.abspath(__file__));sys.path.append(H_);W=(4,3,2);WIN,EFF=2048,8192
class T: on=False;at=();s={}
def tap():
    """K, V as the attention reads them, with their gradients"""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    f0=AF['sdpa']
    def fn(module,q,k,v,*a,**kw):
        if T.on and module.layer_idx in T.at: k.retain_grad();v.retain_grad();T.s[module.layer_idx]=(k,v)
        return f0(module,q,k,v,*a,**kw)
    AF['sdpa']=fn
def reduce_(x,y,g): return ((y-x)*g).abs().mean().item()      # their line
def measure(loss,at,view,quant,ws=W):
    """loss(): forward pass -> scalar. view(x, z, role): layer place z's K or V, or its gradient, in the basis and layout it is rounded in. -> [2 pairs, K V, widths, layers], loss"""
    T.at=tuple(at);T.s={};T.on=True
    try: l=loss()
    finally: T.on=False
    l.backward();n=len(at);o=np.zeros((2,2,len(ws),n));assert set(T.s)==set(at)
    with torch.no_grad():
        for r,role in enumerate('KV'):
            X=[view(T.s[i][r].detach(),z,role) for z,i in enumerate(at)];G=[view(T.s[i][r].grad,z,role) for z,i in enumerate(at)]
            for z in range(n):
                for k,w in enumerate(ws):
                    y=quant(X[z],w)
                    for p,g in enumerate((G[z],G[n-1-z])): o[p,r,k,z]=reduce_(X[z],y,g)
    T.s={};return o,float(l.detach())
def ours(key):
    """view and quant of the common code; key: name of the window (its signs)"""
    import ref179,win179,hyb93hp as HP
    def view(x,z,role):
        assert x.shape[0]==1 and x.shape[-1]==256 and x.shape[2]%128==0,x.shape;x=(x[0].float()*win179.pattern(key,z,role).to(x.device))@HP.hadamard(256,x.device).float();return x.transpose(1,2).contiguous() if role=='K' else x
    return view,lambda x,w:ref179.mm(x.to(torch.bfloat16),w).float()
def texts(tok,n):
    """n windows of 2,048 tokens, in the order of seed 42, no two overlap"""
    f=glob.glob('/SSD/actquant_rloop/E-0194/text368/wikitext-train.arrow') or glob.glob('/SSD/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-train.arrow')
    if f: import pyarrow as pa;D=pa.ipc.open_stream(pa.memory_map(f[0])).read_all()['text'].to_pylist()
    else: from datasets import load_dataset;D=load_dataset('wikitext','wikitext-2-raw-v1',split='train')['text']
    ids=tok('\n\n'.join(t for t in D if t.strip()),add_special_tokens=False)['input_ids'];m=len(ids)//WIN;assert m>=n,(m,'windows in the text');p=np.random.RandomState(42).permutation(m)[:n].tolist();return [(i,ids[i*WIN:i*WIN+WIN]) for i in p]
def lm(model,ids):
    """the loss of model(ids, labels = ids, position_ids = 0, 4, ..). The mask of ones is needed: with none, transformers 5 takes positions that do not rise by 1 for texts packed in one row and lets every token see only itself (12-31 21:4x: loss 7.4 in place of about 3, K's gradient 1e-6 of V's; sens368.jsonl is VOID)"""
    d=next(model.parameters()).device;x=torch.tensor([ids],device=d);return model(input_ids=x,labels=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(0,EFF,EFF//WIN,device=d)[None],use_cache=False).loss
def freeze(model,first):
    """only what lies behind the first attention layer needs a graph (theirs: layer 0's norm; the same gradients)"""
    model.eval();[p.requires_grad_(False) for p in model.parameters()];first.input_layernorm.weight.requires_grad_(True)
def main(out,n=512):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    assert not os.path.exists(out),out+' is on file';A='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16';A=os.environ.get('M368',A);tok=AutoTokenizer.from_pretrained(A);X=texts(tok,n);tap()
    model=AutoModelForCausalLM.from_pretrained(A,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa');c=model.config;c=getattr(c,'text_config',c);at=[i for i,t in enumerate(c.layer_types) if t=='full_attention'];L=next(m.layers for _,m in model.named_modules() if hasattr(m,'layers') and len(m.layers)==c.num_hidden_layers);assert len(at)==8 and c.num_key_value_heads==4 and c.head_dim==256,at
    freeze(model,L[at[0]]);R=[];ls=[];t=time.time()
    for q,(i,ids) in enumerate(X):
        o,l=measure(lambda:lm(model,ids),at,*ours(f'sens368_{i}'));model.zero_grad(set_to_none=True);assert np.isfinite(o).all();R.append(o);ls.append(l)
        if q%16==0 or q==n-1: print(f'[sens368] window {q+1} of {n}, loss {np.mean(ls):.3f}, {time.time()-t:.0f} s, card {torch.cuda.max_memory_allocated()/2**30:.1f} GiB',flush=True)
    R=np.array(R);m,se=R.mean(0),R.std(0)/n**.5;J={p:{r:{str(w):m[a,b,k].tolist() for k,w in enumerate(W)} for b,r in enumerate('KV')} for a,p in enumerate(('paper','code'))}
    J.update(n=n,window=WIN,effective=EFF,layers=at,mean_loss=float(np.mean(ls)),text='WikiText-2 raw train, windows of seed 42',windows=[i for i,_ in X],model=A,code_sha=hashlib.sha256(b''.join(open(os.path.join(H_,f),'rb').read() for f in('sens368.py','ref179.py','win179.py'))).hexdigest()[:16]);np.savez(out+'.npz',s=R,loss=ls);json.dump(J,open(out,'w'),indent=1)
    for a,p in enumerate(('paper','code')): print(f'[sens368] {p}: K + V x 1e7 a layer '+'; '.join(f'{w} bit '+' '.join(f'{v*1e7:.2f}' for v in m[a,:,k].sum(0)) for k,w in enumerate(W))+f'; largest standard error {(se[a]/m[a]).max():.1%}',flush=True)
    assert np.mean(ls)<4.5,('the forward pass is not the model own',np.mean(ls));s=m[0].sum(0);assert (s[0]<s[1]).all() and (s[1]<s[2]).all(),'not falling with the width';print('[sens368] DONE',out,flush=True)
if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 512)

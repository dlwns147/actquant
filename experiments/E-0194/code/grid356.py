"""grid356.py --seed S (step 356, container, 1 GPU): the measured table of 2611.38968 (decode NLL of every KV width x state width, WikiText-2 test, 256 prefill + 256 teacher-forced single steps, 20 windows a seed;
same windows, weights and loop as grid173's hybridquant run) taken again with the codecs arm S runs. Cells: KV {16 = exact, 4, 3, 2} x state {16 = exact, 8, 6, 4, 3, 2}; one jsonl row a (cell, seed), resumable.
STATE  one width b for all 24 x 32 heads: StateQuant's GGA+PW (methods_ext/gga.py PureWrite, m = 8 FP8 pairs, over step_quant.fit; row weights of E-0189 DB7.pt, the file the arm's plans are made from).
       Prompt run exact in one pass, its state coded once at the end, queue empty; then every decoded token: matrix re-rounded, oldest pair merged. The library's op patch (patch._patched) names the layer;
       the decode step itself is written here in FP32 (the library's apply() would pass the queue state through transformers' torch op, which casts it to BF16)
KV     KIVI min / max over 128 (K per channel along 128 tokens, V per token along 128 channels) after RoPE in the basis D H (kp355/win179.py pattern(), one +-1 pattern a window, attention layer, K | V).
       n cached tokens: K keeps the last n % 128 exact, V the last 128; each token is coded once from its exact value (a second, exact copy is held). Prompt: read exact, coded at its end
CHECKS (asserted) selftest(): KV codes = win179.code with E-0195 drv3.fq on the engine's quant_pack / unpack, bit for bit; the state fit used = step_quant.fit (torch); prompt + 16 steps = Algorithm 1 written out;
       with a model: exact / exact cell = the unpatched model's NLL (|diff| <= 1e-4 nats); blocks coded and state roundings of every batch = closed form (256 + 256: K 4 blocks, V 384 tokens, 257 roundings a layer)"""
import os,sys,json,time,math,argparse,types,collections,importlib.util
os.environ.setdefault('USE_HUB_KERNELS','NO')
import torch
from statequant.step_quant import StepQuant,fit
from statequant.methods_ext.gga import PureWrite,fp8_vec
from statequant.patch import _patched,_LAYER
from statequant.families import Piece,BY_NAME
from statequant.schedule import Schedule
from transformers import cache_utils
HERE=os.path.dirname(os.path.abspath(__file__));EXP=os.path.join(HERE,'..','..');BF=torch.bfloat16
A='/SSD/actquant_rloop/';KVS,SBS=(16,4,3,2),(16,8,6,4,3,2)
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
W9=module('win179_356',os.path.join(HERE,'kp355','win179.py'))
def hadamard(n,dev):
    h=torch.ones(1,1)
    while h.shape[0]<n: h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    return (h/math.sqrt(n)).to(dev)
HAD={}
# ---------------------------------------------------------------- KV
def kivi(x,w):
    """BF16 [..., 128 i] -> min / max code of every 128 along the last dim, BF16"""
    L=2**w-1;g=x.float().reshape(*x.shape[:-1],-1,128);lo,hi=g.amin(-1,keepdim=True),g.amax(-1,keepdim=True);u=((hi-lo)/L).clamp_min(1e-10)
    return (((g-lo)/u).round().clamp_(0,L)*u+lo).reshape(x.shape).to(BF)
def coded(y,role,w):
    """rotated [..., n, 256]: K along tokens of a channel, V along channels of a token"""
    return kivi(y.transpose(-1,-2),w).transpose(-1,-2) if role=='K' else kivi(y,w)
def kvcode(x,role,w,d):
    """[B, heads, n, 256] -> stored values in the model's basis; d [B, 256] the signs: rotate by D H, code, rotate back"""
    m=HAD.setdefault(x.device,hadamard(x.shape[-1],x.device));d=d[:,None,None]
    y=((x.float()*d)@m).to(BF);return ((coded(y,role,w).float()@m.T)*d).to(x.dtype)
class KVL(getattr(cache_utils,'DynamicLayer',object)):
    """one attention layer: exact copy (ek, ev) and what is stored (sk, sv); w = None: exact"""
    def __init__(s,w,dk,dv,total):
        if hasattr(cache_utils,'DynamicLayer'): super().__init__()
        s.w,s.d,s.total=w,dict(K=dk,V=dv),total;s.n=s.kb=s.vt=0;s.ek=None
    def update(s,k,v,*a,**q):
        B,H,T,D=k.shape
        if s.ek is None: s.ek,s.ev,s.sk,s.sv=(torch.zeros(B,H,s.total,D,dtype=k.dtype,device=k.device) for _ in range(4));s.is_initialized=True
        n,m=s.n,s.n+T
        for z,x in((s.ek,k),(s.ev,v),(s.sk,k),(s.sv,v)): z[:,:,n:m]=x
        out=tuple(z[:,:,:m].contiguous().clone() for z in((s.ek,s.ev) if s.w is None else (s.sk,s.sv)))      # what is stored for [0, n), the new tokens exact
        if s.w is not None:
            for j in range(s.kb,m//128): s.sk[:,:,128*j:128*j+128]=kvcode(s.ek[:,:,128*j:128*j+128],'K',s.w,s.d['K'])
            s.kb=max(s.kb,m//128);t=max(0,m-128)
            if t>s.vt: s.sv[:,:,s.vt:t]=kvcode(s.ev[:,:,s.vt:t],'V',s.w,s.d['V']);s.vt=t
        s.n=m;s.keys,s.values=s.ek[:,:,:m],s.ev[:,:,:m];return out
    def get_seq_length(s,*a): return s.n
# ---------------------------------------------------------------- state
class Base(StepQuant):
    """uniform plan {layer: (widths [32], row weights [32, 128])}; counts the roundings"""
    def __init__(s,b,w,backend):
        super().__init__(4,backend=backend);s.plan={i:(torch.full((x.shape[0],),b,dtype=torch.long,device=x.device),x) for i,x in w.items()};s.masks={i:p[0]==16 for i,p in s.plan.items()};s.n=collections.Counter()
    def quantize(s,S,layer): s.n[layer]+=1;return super().quantize(S,layer)
class PW(PureWrite):
    lean=False      # step() returns the logical state, which nobody reads here: not built
    def _logical(s,st): return st['O'] if s.lean else super()._logical(st)
ST=types.SimpleNamespace(pw=None,prefill=256,calls=collections.Counter())
def prompt_state(pw,pc,i,S):
    pw.step(types.SimpleNamespace(pc=pc,layer=i,S_out=S,start=True,prompt_end=True))
def decode_state(pw,pc,i):
    """one token -> (readout [B, 1, H, d_v], full update in FP32); pw.layers[i] moves on (Algorithm 1)"""
    S1=pw.prepare(None,i,pc);d=pw.output_delta(i);x=pc.inputs();q,k,v,beta=(x[n][:,0].float() for n in('q','k','v','beta'));a=x['log_decay'][:,0].float().exp()
    Sa=a[...,None,None]*S1;u=beta[...,None]*(v-torch.einsum('bhk,bhkv->bhv',k,Sa));Sn=Sa+k[...,None]*u[:,:,None,:];o=torch.einsum('bhk,bhkv->bhv',q,Sn)[:,None]
    pw.lean=True;pw.step(types.SimpleNamespace(pc=pc,layer=i,S_out=Sn,start=False,prompt_end=False));pw.lean=False
    return (o if d is None else o+d),Sn
class Op:
    """what the library's patch puts in place of torch_chunk / torch_recurrent_gated_delta_rule"""
    def __init__(s,orig,schedule,boundary,positions,family,op): s.orig,s.fam,s.op=orig,family,op
    def __call__(s,*args,**kw):
        kw2={**dict(zip(s.op.positional,args)),**kw};i=_LAYER.get();first=kw2.get('initial_state') is None;ST.calls['prompt' if first else 'decode']+=1
        if ST.pw is None: return s.orig(*args,**kw)
        pc=Piece(kw2,s.fam,i);T=kw2['q'].shape[1]
        if first:
            assert T==ST.prefill and kw2.get('output_final_state'),('the prompt is not one pass',T);o,S=s.orig(*args,**kw);prompt_state(ST.pw,pc,i,S.float());return o,ST.pw.layers[i]['O'].to(S.dtype)
        assert T==1 and i in ST.pw.layers;o,Sn=decode_state(ST.pw,pc,i);return o.to(kw2['v'].dtype),Sn
# ---------------------------------------------------------------- self test
def engine_fq():
    """E-0195 drv3.fq on engine93hq's qpack / qunpack and E-0080's quant_pack / unpack (G = 128), read from their sources"""
    def cut(f,a,b): t=open(os.path.join(EXP,f)).read();i=t.index(a);return t[i:t.index(b,i)]
    p=dict(torch=torch,G=128);exec(cut('E-0080/code/packed80.py','def _sh(','class Page:'),p)
    q=dict(torch=torch,G=128,HP=types.SimpleNamespace(p80=lambda:p));exec(cut('E-0093/code/engine93hq.py','def pack3(c):','if TRITON:'),q)
    d=dict(torch=torch,Q=types.SimpleNamespace(qpack=q['qpack'],qunpack=q['qunpack']));exec(cut('E-0195/code/drv3.py','def fq(','ST = {}'),d);return d['fq']
def same(a,b): return float(((a-b).abs()>1e-3*b.abs()+1e-6).float().mean())
def selftest(w,backend,dev):
    torch.manual_seed(356);g=torch.Generator().manual_seed(356);R=lambda *s:torch.randn(*s,generator=g).to(dev)
    W9.g={'FQ':engine_fq()};d=torch.stack([W9.pattern('t%d'%b,0,'K') for b in range(2)]).to(dev);H=hadamard(256,dev)
    for role in 'KV':
        x=R(2,4,256,256).to(BF)*R(2,4,1,256).to(BF).exp();y=((x.float()*d[:,None,None])@H).to(BF)
        for b in(4,3,2):
            c=coded(y,role,b).reshape(8,256,256);ref=W9.code(y.reshape(8,256,256),role,b);assert torch.equal(c,ref),(role,b,'KV code differs from win179.code')
            v=kvcode(x,role,b,d);back=(c.reshape(y.shape).float()@H.T)*d[:,None,None];assert torch.equal(v,back.to(BF)) and not torch.equal(v,x),(role,b)
    print('[check] KV: coded() = win179.code(drv3.fq on the engine pack) bit for bit, K and V, 4 3 2 bit',flush=True)
    wl=w[0];Hh,K=wl.shape;V=128;B=2;o_=[]
    for b in(8,6,4,3,2):
        base=Base(b,{0:wl},backend);S=R(B,Hh,K,V)*R(B,Hh,K,1).exp();x=base.quantize(S,0);ref=fit(S,base.plan[0][0],wl,32);f=same(x,ref);o_.append(f'{b} bit {f:.1e}');assert f<2e-3,('state fit differs from step_quant.fit',b,f)
        # prompt + 16 steps against Algorithm 1 written out (queue exact in Python, torch fit)
        pw=PW(base,m=8);gdn=BY_NAME['gdn'];S0=R(B,Hh,K,V)*.1
        mk=lambda T:dict(q=R(B,T,Hh,K),k=R(B,T,Hh,K),v=R(B,T,Hh,V),g=-R(B,T,Hh).abs()*.05,beta=torch.sigmoid(R(B,T,Hh)),initial_state=None,use_qk_l2norm_in_kernel=True)
        prompt_state(pw,Piece(mk(4),gdn,0),0,S0);F=lambda z:fit(z,base.plan[0][0],wl,32);O=F(S0);Q=[];eo=es=0.
        for t in range(16):
            pc=Piece(mk(1),gdn,0);y=pc.inputs();q,k,v,beta=(y[n][:,0] for n in('q','k','v','beta'));a=y['log_decay'][:,0].exp()
            Ap=lambda p:a[...,None]*(p-beta[...,None]*k*(k*p).sum(-1,keepdim=True));AO=a[...,None,None]*(O-beta[...,None,None]*k[...,None]*torch.einsum('bhk,bhkv->bhv',k,O)[:,:,None])
            Q=[(fp8_vec(Ap(p)),z) for p,z in Q];full=AO+sum(p[...,None]*z[:,:,None] for p,z in Q)+(beta[...,None]*k)[...,None]*v[:,:,None];ro=torch.einsum('bhk,bhkv->bhv',q,full)
            if len(Q)==8: p,z=Q.pop(0);AO=AO+p[...,None]*z[:,:,None]
            O=F(AO);Q.append((fp8_vec(beta[...,None]*k),fp8_vec(v)))
            got,_=decode_state(pw,pc,0);eo=max(eo,float((got[:,0]-ro).norm()/ro.norm()));es=max(es,same(pw.layers[0]['O'],O));O=pw.layers[0]['O']      # O carried from the program: one rounding's difference is not compounded
        assert eo<1e-3 and es<2e-3 and len(pw.layers[0]['Q'])==8 and base.n[0]==18,('PW differs from Algorithm 1',b,eo,es)
        o_[-1]+=f' (PW 16 steps: readout {eo:.1e}, matrix {es:.1e})'
    print(f'[check] state, backend {backend}: share of entries off step_quant.fit by > 1e-3: '+', '.join(o_),flush=True)
# ---------------------------------------------------------------- decode
def decode(model,ids,prefill,decode_n,kv,sb,w,backend,names):
    """hybridquant.eval.decode_nll_batch's loop; kv / sb = 16: exact. -> per-window mean NLL"""
    dev=ids.device;B=len(ids);total=prefill+decode_n;cache=cache_utils.DynamicCache(config=model.config);att=[i for i,t in enumerate(model.config.layer_types) if t=='full_attention'];L=[]
    for z,i in enumerate(att):
        assert type(cache.layers[i]).__name__=='DynamicLayer',type(cache.layers[i]);d={r:torch.stack([W9.pattern(n,z,r) for n in names]).to(dev) for r in 'KV'}
        cache.layers[i]=KVL(None if kv==16 else kv,d['K'],d['V'],total);L.append(cache.layers[i])
    base=None if sb==16 else Base(sb,w,backend);ST.pw=None if base is None else PW(base,m=8);ST.prefill=prefill;ST.calls.clear()
    out=model(input_ids=ids[:,:prefill],past_key_values=cache,use_cache=True,logits_to_keep=1);lg=out.logits[:,-1].float();s=torch.zeros(B,dtype=torch.float64,device=dev)
    for pos in range(prefill,total):
        s+=-torch.log_softmax(lg,-1).gather(1,ids[:,pos:pos+1])[:,0].double();lg=model(input_ids=ids[:,pos:pos+1],past_key_values=cache,use_cache=True,logits_to_keep=1).logits[:,-1].float()
    for l in L: assert (l.n,l.kb,l.vt)==((total,0,0) if kv==16 else (total,total//128,max(0,total-128))),('KV blocks',l.n,l.kb,l.vt)
    n=len(w);assert dict(ST.calls)==dict(prompt=n,decode=n*decode_n),('GDN calls',dict(ST.calls))
    if base is not None: assert dict(base.n)=={i:1+decode_n for i in range(n)},('state roundings',dict(base.n))
    ST.pw=None;o=(s/decode_n).tolist();assert all(map(math.isfinite,o)),('not finite',kv,sb);return o
def patched(model): return _patched(model,Schedule(prefill=1<<30,decode=1,buffer_bits=0),None,carry=Op)
def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--model',default=A+'models/q35_4b_w4awqclipstd_bf16');p.add_argument('--plan',default=A+'E-0189/plans/DB7.pt');p.add_argument('--out')
    p.add_argument('--n-docs',type=int,default=20);p.add_argument('--batch-size',type=int,default=20);p.add_argument('--prefill',type=int,default=256);p.add_argument('--decode',type=int,default=256);p.add_argument('--backend',default='auto',choices=['auto','torch','triton'])
    p.add_argument('--cells',help='kv:state,... (16 = exact); default all 24');p.add_argument('--selftest-only',action='store_true');a=p.parse_args()
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');backend=a.backend if a.backend!='auto' else ('triton' if dev.type=='cuda' and importlib.util.find_spec('triton') else 'torch')
    P=torch.load(a.plan,map_location='cpu',weights_only=False)['plan'];w={i:P[k][1].to(dev).float().contiguous() for i,k in enumerate(sorted(P,key=int))};assert len(w)==24 and all(x.shape==(32,128) for x in w.values())
    torch.set_grad_enabled(False);selftest(w,backend,dev)
    if a.selftest_only: return
    out=a.out or f'{A}E-0194/b/g356_{a.seed}.jsonl';os.makedirs(os.path.dirname(out) or '.',exist_ok=True)
    cells=[tuple(map(int,c.split(':'))) for c in a.cells.split(',')] if a.cells else [(k,b) for k in KVS for b in SBS];assert all(k in KVS and b in SBS for k,b in cells)
    key=lambda r:(r['kv_bits'],r['state_bits'],r['seed'],r['n_docs'],r['prefill'],r['decode']);done={key(json.loads(l)) for l in open(out) if l.strip()} if os.path.exists(out) else set()
    from hybridquant import load_model
    from hybridquant.data import load_docs
    model,tok=load_model(a.model,dtype='auto');assert len(model.config.layer_types)==32
    docs=load_docs('wikitext2',tok,a.n_docs,a.prefill+a.decode,a.seed);assert len(docs)==a.n_docs
    batches=[(torch.cat(docs[i:i+a.batch_size]).to(model.device),[f'wt2|{a.seed}|{j}' for j in range(i,min(i+a.batch_size,len(docs)))]) for i in range(0,len(docs),a.batch_size)]
    # exact / exact against the model with nothing patched
    ids=batches[0][0];c=cache_utils.DynamicCache(config=model.config);lg=model(input_ids=ids[:,:a.prefill],past_key_values=c,use_cache=True,logits_to_keep=1).logits[:,-1].float();s=0
    for pos in range(a.prefill,ids.shape[1]):
        s=s-torch.log_softmax(lg,-1).gather(1,ids[:,pos:pos+1])[:,0].double();lg=model(input_ids=ids[:,pos:pos+1],past_key_values=c,use_cache=True,logits_to_keep=1).logits[:,-1].float()
    plain=s/a.decode;del c
    with patched(model):
        x=torch.tensor(decode(model,ids,a.prefill,a.decode,16,16,w,backend,batches[0][1]),dtype=torch.float64,device=plain.device);e=float((x-plain).abs().max())
        print(f'[check] exact / exact against the unpatched model, first {len(x)} windows: largest |NLL difference| {e:.2e} (tolerance 1e-4)',flush=True);assert e<=1e-4
        for kv,sb in cells:
            r=dict(model=a.model,dataset='wikitext2',label=f'K{kv}_V{kv}_S{sb}_pw356',kv_bits=kv,state_bits=sb,seed=a.seed,n_docs=a.n_docs,prefill=a.prefill,decode=a.decode,batch_size=a.batch_size,
                   dtype=str(next(model.parameters()).dtype).replace('torch.',''),codec='GGA+PW m8 nearest, DB7 row weights | KIVI 128 in D H, window 128',backend=backend,error_feedback=False)
            if key(r) in done: print('done already',kv,sb);continue
            t=time.time();nll=[v for ids,names in batches for v in decode(model,ids,a.prefill,a.decode,kv,sb,w,backend,names)]
            r.update(per_doc_nll=nll,mean_nll=sum(nll)/len(nll),sec=time.time()-t)
            with open(out,'a') as f: f.write(json.dumps(r)+'\n')
            print(f"seed {a.seed} KV {kv:2} state {sb:2}: NLL {r['mean_nll']:.4f} ({r['sec']:.0f}s); KV blocks and state roundings = closed form",flush=True)
    print('done:',out)
if __name__=='__main__': main()

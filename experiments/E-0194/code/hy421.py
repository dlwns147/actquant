"""hy421.py run OUT SPEC.. | test (container aqrl_e187; step 421, 01-02): V BELOW 2 BIT, AND DOES A SCORE HAVE ANYTHING TO DECIDE ONCE THE LAST WIDTH IS NOT FORCED. Qwen3.5-4B W4, given texts, state exact, KL(uncompressed || arm) over the generated tokens
READ   parallel forward; attention at token t reads K coded below 128 (t // 128), V coded up to t - 129, the newest exact (win179.py's rule; exact part 0-127 K, 128 V)
CODE   random signs, Hadamard, groups of 128 (K along tokens, V along channels), min / max; narrower = from the stored code (4 > 3 > 2), as win179.lowered
       1-bit V, two forms, both from the stored 2-bit values, 2 parameters a group as before (1.25 bit a value): m = min / max (levels = the extremes); s = mean +- mean absolute deviation (the two-level code of least squared error at a mean split). s is NOT the KIVI code: told wherever it is named
       g = V at 2 bit with levels mean -+ .9816, .. of a normal (Lloyd), bytes as 2 bit: control, is s good only because min / max is bad at few bits?   t = three levels (mean, +- 1.2240 sd, edge .6120), 1.6 + .25 bit
ARMS   widths static over the whole text (crude: the real method lowers late). K2V3 K2V2 K2Vs K2Vm K2Vg K2Vt K3V3 K4V4; a<u>: V head unit u (layer x 4 + head, 32) alone 3 > 2 on K2V3; b<u>: alone 2 > s on K2V2
       then half the 32 units: best / worst by the mean damage measured ON THE OTHER TEXTS (share of a text's sum), 4 random halves, at both levels
OUT    npz: rid, arm, kl, tokens, kl of last 2,048. LAST LINE '[hy421] DONE'
FROZEN 2027-01-02 before output: in texts summed log-ratio, 8 texts resampled
 DEAD (1 bit): (K2Vs - K2V2) / (K2V2 - K2V3) > 2, same bytes freed
 ROOM FOR A SCORE at a level: random half's extra KL / best half's >= 1.5 with lower end > 1.2, AND the gap >= .25 of the base's KL. Prediction of the account 'a score fails because the last widths are forced and cheap': no room at 3 > 2, room at 2 > 1. No room at 2 > 1 either: the account is wrong, units are alike, and contribution 1 cannot be rescued by a wider menu
Forecast (lead): s / (3>2) 1.8; m far above; room 3>2 ratio 1.4 with gap .1; 2>1 ratio 1.8 with gap .4"""
import sys,json,time,zlib,numpy as np,torch
A_='/SSD/actquant_rloop/'
def had(n,d):
    H=torch.ones(1,1,device=d)
    while len(H)<n: H=torch.cat([torch.cat([H,H],1),torch.cat([H,-H],1)])
    return H/n**.5
def grp(x,role): z=(x.transpose(-1,-2) if role=='K' else x);return z.reshape(*z.shape[:-1],-1,128)
def ung(q,role,sh): z=q.reshape(*q.shape[:-2],-1);return z.transpose(-1,-2) if role=='K' else z
def mm(q,w):
    lo,hi=q.amin(-1,keepdim=True).bfloat16().float(),q.amax(-1,keepdim=True).bfloat16().float();L=2**w-1;u=((hi-lo)/L).clamp_min(1e-10);return ((q-lo)/u).round().clamp(0,L)*u+lo
def down(q,w):
    """stored w + 1 bit -> middle of two neighbouring levels -> w bit"""
    L=2**(w+1)-1;lo,hi=q.amin(-1,keepdim=True),q.amax(-1,keepdim=True);u=((hi-lo)/L).clamp_min(1e-10);return mm(((q-lo)/u).round().clamp(0,L).div(2,rounding_mode='floor')*2*u+.5*u+lo,w)
def few(q,f):
    m=q.mean(-1,keepdim=True).bfloat16().float();y=q-m
    if f=='s': return m+torch.where(y>=0,1.,-1.)*y.abs().mean(-1,keepdim=True).bfloat16().float()
    s=y.square().mean(-1,keepdim=True).sqrt().bfloat16().float()
    if f=='t': return m+s*1.2240*torch.sign(y)*(y.abs()>.6120*s)
    return m+s*torch.sign(y)*torch.where(y.abs()>.9816*s,1.5104,.4528)
def code(x,role,ws):
    """x [.., heads, n, 256] rotated; ws = a width a head: 4 3 2 | s m g t"""
    q=grp(x.float(),role);S={4:mm(q,4)};need=set(ws)
    if need&{3,2,'s','m'}: S[3]=down(S[4],3)
    if need&{2,'s','m'}: S[2]=down(S[3],2)
    if 's' in need: S['s']=few(S[2],'s')
    if 'm' in need: S['m']=down(S[2],1)
    for f in('g','t'):
        if f in need: S[f]=few(q,f)
    return torch.stack([ung(S[w],role,0)[h] for h,w in enumerate(ws)])
class C: arms=None;lay=None;group='';H=None
def sg(z,role,d): return (torch.randint(0,2,(256,),generator=torch.Generator().manual_seed(zlib.crc32(repr(('KVSIGN',C.group,int(z),role)).encode())))*2.-1).to(d)
def attn(mod,q,k,v,mask,scaling=None,**kw):
    z=C.lay[mod.layer_idx];B,nh,T,D=q.shape;r=nh//k.shape[1];H=C.H[D];dk,dv=sg(z,'K',q.device)[:D],sg(z,'V',q.device)[:D];out=[];jj=torch.arange(T,device=q.device)
    for b in range(B):
        a=C.arms[b];K=(k[b].float()*dk)@H;Vv=(v[b].float()*dv)@H;Q=(q[b].float()*dk)@H;nb=128*(T//128)
        if a is None: Kc,Vc=K,Vv
        else: Kc=K.clone();Kc[:,:nb]=code(K[:,:nb],'K',a[0][z]);Vc=code(Vv,'V',a[1][z])
        K,Kc,Vv,Vc=(x.repeat_interleave(r,0) for x in(K,Kc,Vv,Vc));o=[]
        for s in range(0,T,1024):
            t=jj[s:s+1024,None];e=int(t[-1])+1;j=jj[None,:e];S=torch.where(j<128*(t//128),Q[:,s:s+1024]@Kc[:,:e].transpose(1,2),Q[:,s:s+1024]@K[:,:e].transpose(1,2))*mod.scaling
            P=S.masked_fill(j>t,float('-inf')).softmax(-1);old=j<=t-129;o.append((P*old)@Vc[:,:e]+(P*~old)@Vv[:,:e])
        out.append((torch.cat(o,1)@H.T)*dv)
    return torch.stack(out).to(v.dtype).transpose(1,2).contiguous(),None
def unit(base,to,us):
    W=[[base]*4 for _ in range(8)]
    for u in us: W[u//4][u%4]=to
    return W
al=lambda w:[[w]*4 for _ in range(8)]
REFS=dict(K4V4=(4,4),K3V3=(3,3),K2V3=(2,3),K2V2=(2,2),K2Vs=(2,'s'),K2Vm=(2,'m'),K2Vg=(2,'g'),K2Vt=(2,'t'))
@torch.no_grad()
def main(out,specs):
    from transformers import AutoModelForCausalLM;from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    X=[]
    for s in specs: J=json.load(open(A_+f'E-0191/specs/{s}.json'));X.append(J['rows'][0])
    M=AutoModelForCausalLM.from_pretrained(J['model'],dtype=torch.bfloat16,device_map='cuda',use_kernels=False,attn_implementation='sdpa').eval();att=[i for i,t in enumerate(M.config.get_text_config().layer_types) if t=='full_attention'];assert len(att)==8;C.lay={i:z for z,i in enumerate(att)};C.H={256:had(256,'cuda')};AF['kv421']=attn
    R=[];D={}
    def text(x,arms,own=False):
        ids=torch.tensor([x['prompt_ids']+x['gen'][:-1]],device='cuda');T=ids.shape[1];p=len(x['prompt_ids'])-1;C.group=str(x['rid'].split('|')[0]);nb=max(1,48000//T);hid=lambda n:M.model(input_ids=ids.expand(n,-1),use_cache=False).last_hidden_state[:,p:]
        def kl(a,b): return torch.cat([(l.exp()*(l-M.lm_head(w).float().log_softmax(-1))).sum(-1) for u,w in zip(a.split(512),b.split(512)) for l in[M.lm_head(u).float().log_softmax(-1)]])
        if x['rid'] not in D:
            M.set_attn_implementation('sdpa');h0=hid(1)[0];M.set_attn_implementation('kv421');C.arms=[None];h1=hid(1)[0];e=float(kl(h0,h1).mean());print(f"{x['rid']} T {T}: our attention, nothing coded, against the model's own: KL {e:.2e} a token",flush=True);assert e<2e-3;D[x['rid']]=h1
        M.set_attn_implementation('kv421');nm=list(arms);res={}
        for i in range(0,len(nm),nb):
            C.arms=[arms[n] for n in nm[i:i+nb]];h=hid(len(C.arms))
            for n,y in zip(nm[i:i+nb],h): z=kl(D[x['rid']],y);res[n]=float(z.sum());R.append((x['rid'],n,float(z.sum()),len(z),float(z[-2048:].sum())))
        return res
    S1={n:(al(k),al(v)) for n,(k,v) in REFS.items()};S1.update({f'a{u}':(al(2),unit(3,2,[u])) for u in range(32)});S1.update({f'b{u}':(al(2),unit(2,'s',[u])) for u in range(32)});E=[]
    for x in X: t0=time.time();r=text(x,S1);E.append(r);print(x['rid'],{n:round(r[n]/len(x['gen']),4) for n in REFS},f'{time.time()-t0:.0f} s',flush=True);save(out,R)
    g=np.random.default_rng(421);rnd=[sorted(g.permutation(32)[:16].tolist()) for _ in range(4)]
    for i,x in enumerate(X):
        S2={}
        for l,base,lo,to in(('a','K2V3',3,2),('b','K2V2',2,'s')):
            d=np.mean([(lambda q:q/np.abs(q).sum())(np.array([r[f'{l}{u}']-r[base] for u in range(32)])) for k,r in enumerate(E) if k!=i or len(E)==1],0);o=np.argsort(d).tolist()
            for n,us in [('best',o[:16]),('worst',o[16:])]+[(f'rnd{k}',q) for k,q in enumerate(rnd)]: S2[l+n]=(al(2),unit(lo,to,us))
        r=text(x,S2);print(x['rid'],{n:round(v/len(x['gen']),4) for n,v in r.items()},flush=True);save(out,R)
    print('[hy421] DONE',flush=True)
def save(out,R): np.savez(A_+f'E-0194/b/{out}.jsonl.npz',rid=[r[0] for r in R],arm=[r[1] for r in R],kl=[r[2] for r in R],n=[r[3] for r in R],last=[r[4] for r in R])
def test():
    torch.manual_seed(0);x=torch.randn(4,256,256);H=had(256,'cpu');assert torch.allclose(H@H.T,torch.eye(256),atol=1e-5)
    for role in 'KV':
        e={w:float((code(x,role,[w]*4)-x).square().mean()) for w in(4,3,2,'s','m','g','t')};n={w:len(torch.unique(grp(code(x,role,[w]*4),role)[0,0,0])) for w in e};print(role,{k:round(v,3) for k,v in e.items()},n);assert n['s']==2 and n['m']<=2 and n['t']==3 and n[2]<=4 and n['g']<=4 and e['s']<e['m']
    y=code(x,'V',[4,3,2,'s']);assert all(torch.equal(y[h],code(x,'V',[w]*4)[h]) for h,w in enumerate([4,3,2,'s']));print('TEST OK')
if __name__=='__main__': test() if sys.argv[1]=='test' else main(sys.argv[2],sys.argv[3:])

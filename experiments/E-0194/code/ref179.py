"""ref179.py (step 179): the window rules of win179.py written down plainly, one token after the other, for ONE layer's K or V of one row; for tests and for the smoke's checks. Its own min / max code, merging, event times and byte count; from the driver only the balancing of the signed code (kvarn, slope1f), its signs and the Hadamard matrix.
Ref(g, x, l, i, role, E)   x: spec row; E [H, p, D] exact prompt. step(t [H, D]): the next token was written. get() -> stored values [H, n, D], coded [H, n], signed code [H, n]"""
import torch
BF=torch.bfloat16;AT=(1,127,128,129,255,256,257,300,640);PQ={4:139264,3:106496,2:73728}
def mm(x,w):
    """min / max code of groups of 128 along the last axis, BF16 ends"""
    s=x.shape;t=x.float().reshape(-1,128);lo,hi=t.min(1,keepdim=True)[0],t.max(1,keepdim=True)[0];d=((hi-lo)/(2**w-1)).clamp_min(1e-10);return (((t-lo)/d).round().clamp(0,2**w-1)*d+lo).to(BF).reshape(s)
def shift(x,w):
    """stored w + 1 bit -> w bit: two neighbouring levels to their middle, then the w-bit code of that"""
    s=x.shape;t=x.float().reshape(-1,128);lo,hi=t.min(1,keepdim=True)[0],t.max(1,keepdim=True)[0];n=2**(w+1)-1;d=((hi-lo)/n).clamp_min(1e-10);c=((t-lo)/d).round().clamp(0,n);return mm(((torch.div(c,2,rounding_mode='floor')*2+.5)*d+lo).reshape(s).to(BF),w)
def widths(x,n,l,role):
    """[4] widths of the heads of layer l after the events of n cached tokens"""
    m=x['meta'];p=len(x['prompt_ids'])
    if m['j']=='SPs': return [m.get('kvw',2)]*4
    if m['j']=='PMK': return [next(w for w in(4,3,2) if (n//128)*PQ[w]<=m['pmk']['nb']*PQ[m['pmk']['fin'][l]])]*4
    w=[4]*4
    for t,e in m['tab']:
        if t<=n:
            for a,b,h,v in e.get('l',[]):
                if a==role and b==l: w[h]=v
    return w
def tokb(w): return 256*w//8+8      # a head's token at a plain code: two groups, two BF16 ends each
def bytes_coded(x,n):
    """coded KV bytes of a row, V token by token"""
    q,d=n//128,max(0,n-128);o=0;pm=x['meta']['j']=='PMK'
    for l in range(8):
        o+=sum(q*(128*256*w//8+1024+(256 if w==2 and not pm else 0)) for w in widths(x,n,l,'K'))
        for w in widths(x,n,l,'V'): c=d//128;o+=d*tokb(w) if w>2 or pm else c*(8192+1024)+(d-128*c)*tokb(3)
    return o
def bytes_exact(n): return (n%128+min(n,128))*8*4*512
class Ref:
    def __init__(s,g,x,l,i,role,E):
        s.g,s.x,s.l,s.i,s.role=g,x,l,i,role;s.pm=x['meta']['j']=='PMK';p=s.p=E.shape[1];s.E=E.clone();s.V=E.clone();s.c=torch.zeros(4,p,dtype=torch.bool,device=E.device);s.s=s.c.clone();s.n=p;s.w=[x['meta'].get('kvw',2) if x['meta']['j']=='SPs' else 4]*4
        for h in range(4):
            if role=='K': [s.block(h,b,s.w[h]) for b in range(p//128)]
            else:
                [s.token(h,t) for t in range(max(0,p-128))];[s.sign(h,b,True) for b in range(max(0,p-128)//128) if s.w[h]==2 and not s.pm]
        s.events()
    def signs(s,b): return s.g['signs']((s.x['group'],s.i,s.role,b),s.V.device).reshape(1,1,-1)
    def sign(s,h,b,slope):
        t=slice(128*b,128*b+128);H=s.g['EF'].HP.hadamard(256,s.V.device).float();d=s.signs(b);r=lambda z:((z.float()@H)*d)@H;f=s.g['slope1f'] if slope else s.g['kvarn'].codec;s.V[h,t]=r(f(r(s.V[h:h+1,t]),s.role)).to(BF)[0];s.c[h,t]=s.s[h,t]=True
    def block(s,h,b,w):
        """K"""
        t=slice(128*b,128*b+128)
        if w==2 and not s.pm: return s.sign(h,b,False)
        z=s.V[h,t].clone();e=z[0].clone()
        if s.pm and b==0: z[0]=z[1]
        z=mm(z.T,w).T
        if s.pm and b==0: z[0]=e
        s.V[h,t]=z;s.c[h,t]=True
        if s.pm and b==0: s.c[h,0]=False
    def token(s,h,t):
        """V"""
        if s.pm and t==0: return
        s.V[h,t]=mm(s.V[h,t],s.w[h] if s.pm else max(3,s.w[h]));s.c[h,t]=True
    def low(s,h,w):
        """everything head h has coded, w + 1 -> w bit"""
        k=s.n//128 if s.role=='K' else max(0,s.n-128)//128;d=128*k if s.role=='K' else max(0,s.n-128)
        if w==2 and not s.pm: return [s.sign(h,b,True) for b in range(k)]
        if s.role=='V': s.V[h,s.pm:d]=shift(s.V[h,s.pm:d],w) if d>s.pm else s.V[h,s.pm:d];return
        for b in range(k):
            t=slice(128*b,128*b+128);z=s.V[h,t].clone();e=z[0].clone()
            if s.pm and b==0: z[0]=z[1]
            z=shift(z.T,w).T
            if s.pm and b==0: z[0]=e
            s.V[h,t]=z
    def events(s):
        v=widths(s.x,s.n,s.l,s.role)
        for h in range(4):
            while s.w[h]>v[h]: s.w[h]-=1;s.low(h,s.w[h])
    def step(s,t):
        t=t[:,None];s.E,s.V=(torch.cat([a,t],1) for a in(s.E,s.V));z=torch.zeros(4,1,dtype=torch.bool,device=t.device);s.c,s.s=(torch.cat([a,z],1) for a in(s.c,s.s));s.n+=1;n=s.n
        if s.role=='V' and n>128: [s.token(h,n-129) for h in range(4)]
        if n%128: return
        for h in range(4):
            if s.role=='K': s.block(h,n//128-1,s.w[h])
            elif n>=256 and s.w[h]==2 and not s.pm: s.sign(h,n//128-2,True)
        s.events()
    def get(s): return s.V,s.c,s.s

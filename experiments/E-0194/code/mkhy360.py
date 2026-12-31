"""mkhy360.py (host): writes hy360.py = hy348.py + arm key cod (a named matrix code for every head of the arm; step 360). Replay only, KV exact in every arm (asserted; kept once, BF16 as the model makes it)."""
s=open('hy348.py').read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
r('"""hy348.py = ','''"""hy360.py = hy348.py + arm key cod (replay; needs state < 16 for the format of the waiting writes; KV exact): the matrix code of the arm, at every fold and at the prompt's end
  base = codec() at 8 bit | b10, b12, b16 = the same code with more levels | fresh = code of the EXACT state of row 0 (nothing builds up) | ysc = own state on the grid (row and column scale) of the exact state | noref = column scale left at the column's largest value (nothing clips) | row = one scale a row, its largest value (nothing clips)
  twin = own state + base's error with a random sign an entry (same size, no bias) | sr = base's grid, stochastic rounding floor(y + U)
  g.err [sample, layer, arm, head] = |S - exact|^2, exact |S|^2 kept in arm 0, after every 32nd fold; wq also bf16
hy348.py = ''')
r("class G: pass","""def cq(x,qm,src=None,refit=True,rnd=False,row=False,gen=None):
    \"\"\"codec() at > 2 bit with qm levels a side; src: scales read from another matrix\"\"\"
    z=x if src is None else src
    if row: c=dv(z.abs().amax(-1,keepdim=True),torch.tensor(float(qm),device=x.device));return c*torch.round(dv(x,c)).clamp(-qm,qm)
    q=lambda y:torch.round(y).clamp(-qm,qm);a=hf(z.abs().mean(-1,keepdim=True).clamp_min(1e-20).sqrt());z0=dv(z,a);c=hf(z0.abs().amax(-2,keepdim=True)/qm)
    if refit: v=a*q(dv(z0,c));den=(v*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(v*z).sum(-2,keepdim=True)/den.clamp_min(1e-30),c))
    y=dv(dv(x,a),c);return a*c*((y+torch.rand(y.shape,generator=gen,device=y.device)).floor().clamp(-qm,qm) if rnd else q(y))
def cod(n,x,e,gen):
    if n=='base': return cq(x,127)
    if n[0]=='b': return cq(x,2**(int(n[1:])-1)-1)
    if n=='fresh': return cq(e,127)
    if n=='ysc': return cq(x,127,src=e)
    if n=='noref': return cq(x,127,refit=False)
    if n=='row': return cq(x,127,row=True)
    if n=='sr': return cq(x,127,rnd=True,gen=gen)
    if n=='twin': return x+(cq(x,127)-x)*(torch.randint(0,2,x.shape,generator=gen,device=x.device)*2.-1)
    raise KeyError(n)
def codes(P,F):
    \"\"\"P = state before the fold [arms, ..], F = after hy348's own fold: arms with cod take their code instead\"\"\"
    for a,n in enumerate(g.cod):
        if n: F[a]=cod(n,P[a],P[0],g.gen)
    return F
class G: pass""")
r("g.fx=None;g.rb=None","g.fx=None;g.rb=None;g.cod=None;g.gen=None")
r("cw=lambda y,w:torch.where(w==1,fp8(y),torch.where(w==2,int8(y),y))","cw=lambda y,w:torch.where(w==1,fp8(y),torch.where(w==2,int8(y),torch.where(w==3,y.bfloat16().float(),y)))")
r("    if g.fold: g.S[j]=fold(g.S[j],bits,None if g.rb is None else rbw(g.rb[g.sl[j]],bits))","""    if g.fold:
        P_=g.S[j];g.S[j]=fold(P_,bits,None if g.rb is None else rbw(g.rb[g.sl[j]],bits))
        if g.cod: g.S[j]=codes(P_,g.S[j])
        if g.cod and (g.t+1)//P9%32==0: z=g.S[j];w=((z-z[:1])**2).sum((-1,-2));w[0]=(z[0]**2).sum((-1,-2));g.err.setdefault((g.t+1)//P9//32-1,{})[g.sl[j]]=w.cpu()""")
r("F_={None:-1,'exact':0,'fp8':1,'int8':2}","F_={None:-1,'exact':0,'fp8':1,'int8':2,'bf16':3}")
r("    for r,x in enumerate((k,v)): g.X[z][r][:,:,n]=x[:,:,0].float();g.E[z][r][:,:,n%(2*SEG)]=g.rot[z].f(x[:,:,0].float(),r)\n    o=sdpa(q.float(),g.X[z][0][:,:,:n+1],g.X[z][1][:,:,:n+1],None,sc).to(q.dtype);","""    for r,x in enumerate((k,v)): g.X[z][r][:,:,n]=x[:,:,0]
    return sdpa(q.float(),g.X[z][0][:,:,:n+1].float(),g.X[z][1][:,:,:n+1].float(),None,sc).to(q.dtype).transpose(1,2)
    """)
r("y=y.float().expand(na,-1,-1,-1);q=torch.zeros(na,Hk,N,D,device='cuda');q[:,:,:P]=y;w=torch.zeros_like(q);w[:,:,:P]=g.rot[z].f(y,r);e=torch.zeros(na,Hk,2*SEG,D,device='cuda');j=torch.arange(max(0,P-2*SEG),P,device='cuda');e[:,:,j%(2*SEG)]=w[:,:,j];X.append(q);R.append(w);E.append(e)","assert y.dtype==torch.bfloat16;q=torch.zeros(na,Hk,N,D,device='cuda',dtype=y.dtype);q[:,:,:P]=y;X.append(q)")
r("        for j in g.S: S0=g.S[j];Z=fold(","        assert not any(q.get('kv') or q.get('ev') for q in ar);g.cod=[q.get('cod') for q in ar];g.gen=torch.Generator('cuda').manual_seed(360+i);g.err={};assert ar[0]['name']=='exact' and g.amp is None\n        for j in g.S: S0=g.S[j];Z=fold(")
r("g.S[j]=Z if g.fx is None else","g.S[j]=codes(S0,Z) if g.fx is None else")
r("nm.append([q['name'] for q in ar]);s=","nm.append([q['name'] for q in ar]);np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.err{i}.npz',err=torch.stack([torch.stack([g.err[a][l] for l in range(len(g.M))]) for a in sorted(g.err)]).numpy(),names=nm[-1]);s=")
r("'peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True);del c;g.X=g.R=g.E=None","'|S - exact| / |S| at the last sample',dict(zip(nm[-1][1:],(lambda w:(w[:,1:].sum((0,2))/w[:,0].sum()).sqrt())(torch.stack([g.err[max(g.err)][l] for l in range(len(g.M))])).numpy().round(4).tolist())),'peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True);del c;g.X=g.R=g.E=None")
r('import codec,fp8,widen,dv;','import codec,fp8,widen,dv,hf;')
s=s.replace('[hy348] DONE','[hy360] DONE')
r("if __name__=='__main__': dict(test=test,","""def test360():
    torch.manual_seed(1);S=torch.randn(6,3,256,128)*torch.randn(6,3,256,1).exp();e=S[0];x=S[1];n=torch.Generator().manual_seed(0)
    assert torch.equal(cod('base',x,e,n),codec(x,8)) and torch.equal(cod('fresh',x,e,n),codec(e,8)) and torch.equal(cod('ysc',e,e,n),codec(e,8)) and torch.equal(cq(x,7),codec(x,4))
    w=lambda k:float((cod(k,x,e,n)-x).norm()/x.norm());E={k:w(k) for k in('base','b10','b12','b16','ysc','noref','row','twin','sr')};print('one-fold error',{k:round(v,6) for k,v in E.items()});assert E['base']/E['b10']>3 and E['b10']/E['b12']>3 and abs(E['twin']/E['base']-1)<1e-3 and 1.2<E['sr']/E['base']<1.7
    m=torch.stack([cod('sr',x,e,n)-x for _ in range(30)]).mean(0);b=cod('base',x,e,n)-x;t=torch.stack([cod('twin',x,e,n)-x for _ in range(30)]).mean(0);print('mean error over 30 draws / base: sr %.3f twin %.3f'%(m.norm()/b.norm(),t.norm()/b.norm()));assert m.norm()/b.norm()<.35 and t.norm()/b.norm()<.25
    y=dv(x,x.abs().mean(-1,keepdim=True).sqrt());c=cod('noref',x,e,n);assert float((c-x).abs().div(x.abs().mean(-1,keepdim=True).sqrt()*y.abs().amax(-2,keepdim=True)/127).max())<.52,'noref clips'
    g.cod=[None,'base',None,'fresh','b12',None];O=codes(S,S.clone());assert torch.equal(O[0],S[0]) and torch.equal(O[1],codec(S[1],8)) and torch.equal(O[2],S[2]) and torch.equal(O[3],codec(S[0],8));print('TEST360 PASS')
if __name__=='__main__': dict(test360=test360,test=test,""")
open('hy360.py','x').write(s)

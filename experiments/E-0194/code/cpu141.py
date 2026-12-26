"""cpu141.py: CPU test of joint141.py on specs/c141.json = the harness of cpu139u.py (its source is taken at import and changed in the places below): stubs = model, prefill, kernels, br185's loop; real = Fork, ledger, install, both KV arenas, 3 -> signed 2 bit, conversion of all 24 layers, tap141, all checks, finish.
The stub's logits and reads depend on what a row stores now (which store is active, 2-bit blocks), so every fork must show at its own token and nowhere before"""
import os,sys,types,numpy as np,torch
import cpu139u as H0,tap141 as TP
s=open(H0.__file__).read();s=s[s.index('def run('):s.index("PART=os.environ")]
def rep(a,b,n=1):
    global s;assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
rep("x['meta']['j']=='LzU' else (W.d[q],W.L[q])","x['meta']['j']!='S0' else (W.d[q],W.L[q])");rep("s2=ss if x['meta']['j']=='LzU' else W.stub","s2=ss if x['meta']['j']!='S0' else W.stub")
rep("((st[q]['mode']>=2)|(W.d[q]['mode']>=2))[live]","((st[q]['mode']>=2)|(W.d[q]['mode']>=2)|EX)[live]")
rep("for q in range(24): st[q]['f32'].fill_(float('nan'))","for q in range(24): st[q]['f32'][~EX]=float('nan')")
rep("EF._pack_rows(s,sl_);return torch.zeros(N,50)","""
            low=(W.d[0]['mode']>=2).float();ex=(st[0]['mode']==0).float();kv=Mo.J.a2.float()/128;sig=.3*low+.05*kv+.01*ex
            for q in range(24): R.ls126.step_ls(None,None,q,*[None]*5,(1+sig).repeat_interleave(32)[:,None].expand(N*32,128).contiguous(),None,None,None,True,N)
            EF._pack_rows(s,sl_);b=torch.randn(1,50,generator=g);return b+sig[:,None]*torch.arange(50)/50""")
rep("e=-(-len(ids)//128);d170.TC.clear()","e=-(-len(ids)//128);e=1 if BR.B.FP['on'] else e;d170.TC.clear()")
i=s.index("q={k:v for k,v in np.load(out+'.j107.npz')");s=s[:i]+"OUT.append(out);n=sum(x['meta']['j'][0]=='S' and x['meta']['j']!='S0' for x in rows);assert W.converted==n and seen==[(x['meta']['j']=='S0',x['meta']['j']=='E') for x in rows],(W.converted,seen)\n"
def go(Mo):
    torch.set_grad_enabled(False);H0.fits();rows=Mo.SPEC['rows'];Mo.CHK=True;Mo.EI.attend_arena_i=lambda *a:None;EX=torch.tensor([x['meta']['j']=='E' for x in rows]);g=dict(vars(H0),V2=Mo.V2,EX=EX,OUT=[]);exec(s,g);in0=TP.install
    def install(rows,R): in0(rows,R);TP.T.prev=lambda *a:None
    TP.install=install;g['run'](Mo,rows,signed=True);z=np.load(g['OUT'][0]+'.r141.npz');k=z['kl_u'][0];p=int(z['plen'][0]);ar=z['arms'].tolist()
    for i,a in enumerate(ar):
        on=np.nonzero(k[i]>1e-9)[0];w=None if a=='U' else int(a[1:]) if a[0] in 'SKC' and a[1:]!='0' else 256 if a=='K0' else p;f=int(on.min()) if len(on) else None;assert f==w,(a,f,w);r=z['rd'][0,i];sg=r[...,0].sum()>0;assert sg==(a!='U')
        if a[0]=='S' and a[1:]!='0': q=ar.index(a);n=z['s'].tolist().index(int(a[1:]));u=r[n,...,0].sum((1,2))/r[n,...,1].sum((1,2));assert abs(u[0]-.09/1.0)<1e-3,u
        print(f'[cpu] {a}: first token with a KL {f}, as asked')
    print('[cpu] windows hold',(z['rd'][0,1,:,:,0,0,1]/128).tolist(),'tokens; bytes freed',int(z['stfree']),int(z['kvfree']),'; ALL PASS')

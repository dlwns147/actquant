"""price164h.py = price103.py's adjoint for EVERY KV HEAD by itself (8 attention layers x (K, V) x 4 heads = 64 units) and every state head, with the DEPLOYED KV codec. price103.py is read at run time and changed by the replacements below (each must occur the told number of times); it is not edited
  codec 'OURS' (KVC): 4 and 3 bit = drv3.fq (min / max, groups of 128), 4 > 3 = drv3.merge3 then fq at 3, 3 > 2 = the signed code of joint144.py (enc with slope1f: random signs a block, rotation, KVarN, slope one on what was stored), 4 > 2 = both in turn; a block written at 2 bit from the start = kvarn.signed of the exact block.
        Sign patterns = the driver's: key (group of the text, layer, role, block). joint144's and kvarn.py's functions are taken from their files at run time. The first 128 tokens are stored like all others (KIVI rule of price103), as in the driver
  kv_G, kv_I, kv_S1w, kv_S1r, kv_S1 [text, s, 8 attention layers, (K, V), 4 HEADS, change (3>2 4>3 4>2 3>3 4>4), ..]: price103's definitions with one head's entries only. kv_IW = one inner product per group of 128 tokens of ONE head. The sum of kv_S1 over the heads = the layer's S1; kv_G and kv_I too
  reference (where the gradient is taken) KV at 4 bit (KREF 4), exact state. State part unchanged: its constants at a head's last width are A2's (A2_cmp = the uniform map's constants, checked equal); A2F, the extra loss of the deployed arms, acts alike before and after a cut and is left out
  same arguments and environment as price103.py; also   codec   CPU test of the codec against the driver's functions and of the sums against price103's (needs the container)"""
import os,sys,ast
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);os.environ.setdefault('KVC','OURS');os.environ.setdefault('KREF','4');os.environ.setdefault('S','1152,4224,6144')
f=os.path.join(HERE,'price103.py');s=open(f).read()
def rep(a,b,k=1):
    global s;c=s.count(a);assert c==k,(a[:80],c);s=s.replace(a,b)
rep("KVC in('KIVI','KVARN')","KVC in('KIVI','KVARN','OURS')")
rep("def on4(f,x,*a):","""def grab(path,names,ns):
    t=open(path).read()
    for n in ast.parse(t).body:
        if isinstance(n,ast.FunctionDef) and n.name in names: exec(ast.get_source_segment(t,n),ns);names=[q for q in names if q!=n.name]
    assert not names,(path,names);return ns
def ours():
    if not hasattr(C,'O'):
        import types as ty;X=os.path.join(HERE,'..','..');k=ty.SimpleNamespace(**{n:v for n,v in grab(os.path.join(X,'E-0195/code/kvarn.py'),['imb','varn','codec'],dict(torch=torch)).items()});C.O=grab(os.path.join(HERE,'joint144.py'),['slope1f'],dict(torch=torch,kvarn=k));C.O['codec']=k.codec
        assert k.codec.__globals__['varn'] is k.varn
    return C.O
def signs(key): return (torch.randint(0,2,(256,),generator=torch.Generator().manual_seed(zlib.crc32(repr(key).encode())))*2-1).float()      # joint144.signs
def pattern(li,role,nb):
    \"\"\"[rows, 1, blocks, 1, D]: the driver's signs of every block; places before a text's token 0 get ones\"\"\"
    k=(li,role,nb)
    if C.sg.get('rows') is not C.rows: C.sg={'rows':C.rows}
    if k not in C.sg:
        L={n:i for i,n in C.ia.items()}[li];d=torch.ones(len(C.rows),nb,256)
        for r,(i,s) in enumerate(C.rows):
            o=(C.Sx-s)//128;assert (C.Sx-s)%128==0;x=C.X[i]
            for b in range(nb-o): d[r,o+b]=signs((x.get('group') or x['rid'],L,role,b))
        C.sg[k]=d[:,None,:,None].to(G.dev)
    return C.sg[k]
def two(x,li,role,slope):
    \"\"\"x [rows, heads, n, D] in the rotated basis -> the signed 2-bit code = joint144.enc\"\"\"
    R,h,n,D=x.shape;H=had(D,x.float()).float();d=pattern(li,role,n//128);r=lambda y:((y.float()@H)*d)@H;f=ours()['slope1f' if slope else 'codec'];u=r(x.view(R,h,-1,128,D));o=torch.cat([f(y,role) for y in u.reshape(-1,128,D).split(256)]);return r(o.view_as(u)).view_as(x).bfloat16()
def ourc(x,role,a,b,li):
    x=x.bfloat16();q=lambda z,w:on4(mm,z,role,w)
    if a==b or b>=16: return x
    if a>=16: return two(x,li,role,False) if b==2 else q(x,b)
    if b==3: return q(on4(merge3,x,role),3)
    return two(x if a==3 else ourc(x,role,4,3,li),li,role,True)
def on4(f,x,*a):""")
rep("b+32/128","b+32/128 if not(KVC=='OURS' and b==2) else 2+((2*256+128) if role=='K' else (2*128+256))*16/32768")
# reference offsets: 4 or 3 bit only, min / max
rep("on4(kvc,z,r,16,KREF)","on4(mm,z,r,KREF)")
rep("f=lambda *a:on4(kvc,a[0],role,*a[1:]).to(kv)","f=lambda *a:ourc(a[0],role,*a[1:],li).to(kv)")
rep("Y[a]=on4(kvc,x,role,16,a)","Y[a]=ourc(x,role,16,a,li)")
# one head at a time: a head axis after (K, V)
rep("s=sm(p,-1);T=C.kv","s=sm(p,-1);T=C.kv      # [part, rows, heads, tokens]")
rep("T['S1r'][:,li,ro,ic]+=sm(s,(2,3)).T;s=s.sum(0);g=sm(p.sum(0).square(),(1,3));w=grp(s.sum(1))","T['S1r'][:,li,ro,:,ic]+=sm(s,3).permute(1,2,0);s=s.sum(0);g=sm(p.sum(0).square(),3);w=grp(s)")
rep("T['G'][:,li,ro,ic,k]+=(g*u).sum(-1);T['I'][:,li,ro,ic,k]+=(s.square()*u).sum((1,2));T['IW'][:,li,ro,ic,k]+=","T['G'][:,li,ro,:,ic,k]+=(g*u).sum(-1);T['I'][:,li,ro,:,ic,k]+=(s.square()*u).sum(-1);T['IW'][:,li,ro,:,ic,k]+=")
rep("T['S1w'][:,li,ro,ic,0]","T['S1w'][:,li,ro,:,ic,0]");rep("T['S1w'][:,li,ro,ic,1+k]","T['S1w'][:,li,ro,:,ic,1+k]")
rep("C.kv=dict(G=z(na,2,len(CHG),2),I=z(na,2,len(CHG),2),IW=z(na,2,len(CHG),2),S1w=z(na,2,len(CHG),1+np_()),S1r=z(na,2,len(CHG),np_()))","C.kv=dict(G=z(na,2,HK,len(CHG),2),I=z(na,2,HK,len(CHG),2),IW=z(na,2,HK,len(CHG),2),S1w=z(na,2,HK,len(CHG),1+np_()),S1r=z(na,2,HK,len(CHG),np_()))")
rep("'kv':(na,2,len(CHG))","'kv':(na,2,HK,len(CHG))");rep("o[k][:,:,:,:,[a==b for a,b in CHG]]","o[k][:,:,:,:,:,[a==b for a,b in CHG]]")
rep("np.nanmean(r['kv_S1']**2,(0,1,2)).round(4)","np.nanmean(r['kv_S1'].sum(4)**2,(0,1,2)).round(4)")
rep("mode=None,cap=None","sg={},mode=None,cap=None")
rep("kvc=KVC,label=","kvc=KVC,kv_heads=HK,groups=[q.get('group') or q['rid'] for q in X[:i+B]],label=")
HK=4
def codec():
    """CPU: ourc against the driver's own enc / FQ / MG / signs, and the per-head sums against price103's layer sums on random gradients"""
    import types as ty;torch.manual_seed(0);G.dev='cpu';C.ia={3:0,7:1};C.rows=[(0,384),(1,512)];C.X=[dict(rid='a',group='ga'),dict(rid='b',group='gb')];C.Sx=512;C.first=torch.tensor([128,0]);R=torch.randn;n=768;x=((R(2,4,n,256)+.4*R(2,4,1,256))*(R(2,4,n,1)*.3).exp()*(R(2,4,1,256)*.4).exp()).bfloat16();O=ours();X=os.path.join(HERE,'..','..')
    ns=dict(torch=torch,D=256,BF=torch.bfloat16,zlib=zlib,EF=ty.SimpleNamespace(HP=ty.SimpleNamespace(hadamard=lambda D,dev:had(D,torch.ones(1)))),kvarn=ty.SimpleNamespace(codec=O['codec']));grab(os.path.join(HERE,'joint144.py'),['signs','enc'],ns);md=dict(torch=torch);grab(os.path.join(X,'E-0195/code/drv3.py'),['merge3'],md)
    for role in 'KV':
        for li,L in((0,3),(1,7)):
            y4=ourc(x,role,16,4,li);y3=ourc(y4,role,4,3,li);y2=ourc(y3,role,3,2,li);n2=ourc(x,role,16,2,li);assert torch.equal(y2,ourc(y4,role,4,2,li))
            for r,o in((0,1),(1,0)):
                U=lambda z:z[r,:,o*128:].reshape(4,-1,128,256).transpose(0,1);k=[(('ga','gb')[r],L,role,b) for b in range(n//128-o)]
                for a,b,m in((ns['enc'](U(y3),role,k,O['slope1f']),U(y2),'3 > 2'),(ns['enc'](U(x),role,k),U(n2),'fresh 2 bit')): assert torch.equal(a,b),(role,L,r,m,float((a.float()-b.float()).abs().max()))
                assert torch.equal(torch.stack([mm(md['merge3'](z,role),role,3) for z in U(y4)]),U(y3)) and torch.equal(torch.stack([mm(z,role,4) for z in U(x)]),U(y4))
        e=lambda a,b:round(float((a.float()-b.float()).square().sum()/b.float().square().sum()),4);print(role,'codec = the driver\'s functions bit for bit, 2 layers x 2 rows PASS; squared error of 4, 3 after 4, 2 after 3, fresh 2 bit:',e(y4,x),e(y3,x),e(y2,x),e(n2,x))
    z=lambda *s:torch.zeros(2,8,2,*s,dtype=torch.float64);gp=R(np_(),2,2,4,n,256).float();kv=torch.stack([x,x*.7]).float();C.kv=dict(G=z(HK,5,2),I=z(HK,5,2),IW=z(HK,5,2),S1w=z(HK,5,1+np_()),S1r=z(HK,5,np_()));C.cap=None;price_kv(1,gp,kv);T=C.kv;assert T['S1w'][:,1].abs().sum()>0
    for r in(0,1):      # by hand, one unit
        for ro,role in enumerate('KV'):
            for ic,(a,b) in enumerate(CHG[:3]):
                Y=ourc(kv[ro],role,16,a,1).float();N=ourc(kv[ro],role,16,b,1).float();cv=ourc(ourc(kv[ro],role,16,a,1),role,a,b,1).float();e=torch.cat([cv[:,:,:256],N[:,:,256:]],2)-Y
                for h in(0,3):
                    f=128 if r==0 else 0;w=(gp[:,ro,r,h,f:].double()*e[r,h,f:].double()).sum(-1);t=w.sum(0);v=dict(S1w=t.sum(),S1r=w.sum(),I=(t**2).sum(),IW=(t.view(-1,128).sum(1)**2).sum())
                    for q,u in v.items(): g=float(T[q][r,1,ro,h,ic].sum());assert abs(g-float(u))<1e-6*max(abs(float(u)),1e-3)+1e-6,(q,g,float(u),r,role,(a,b),h)
    assert all((T[q][...,3:,:]==0).all() for q in T);print('sums of one head = by hand (S1 by write, by read, I, IW), changes that change nothing cost 0 PASS\nprice164h CODEC PASS')
rep("if a[0] in('cpu','tiny')","if a[0]=='codec': return codec()\n    if a[0] in('cpu','tiny')")
g=globals();n_=g['__name__'];i=s.rindex("if __name__=='__main__'");exec(compile(s[:i],'price103(164h)','exec'),g)
if n_=='__main__': main()

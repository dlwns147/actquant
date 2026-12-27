"""joint175.py (step 175, the window check): joint158.py's driver (text read at run time through its own text(), nothing edited) in which a row may store its RECENT KV (tokens not yet in a completed block) coded, token by token, instead of exact. State at 8 bit + PW for ever (store 1 = U8 + U8h, kind HkR), completed blocks at 4 bit
  meta.win = {"keep": k, "b": bits, "src": "stored" | "exact"}: at every token the newest k tokens are exact, every older one that is in no block yet is stored at b bit (b >= 16: as it is). No key win: unchanged row (R = exact window 256)
     W0 = 0, 4, stored | W0x = 0, 4, exact | W128 = 128, 4, stored | W2 = 0, 2, stored | W16 = 0, 16, stored and Y16 = 128, 16, exact (smoke: must be R bit for bit)
  WHY THE CODE IS AS IT IS
  - The engine writes the new token's K and V into its ring of 256 (BF16) and reads the ring in the same call. attend() here codes the slot IN PLACE before that read (as joint166u.py does), so attention can only see what is stored; keep > 0 codes the slot of the token that has just left the newest k. It is inside the captured graph: masks are tensors, no branch on a row
  - Token code = drv3.fq(x, 'V', b) for K AND V: min / max, groups of 128 along the head dimension of one token (a token alone has no group along time), in the ring's own rotated basis, ends in BF16. That is our V block code, so coding a finished V block from coded values changes almost nothing; K blocks group 128 TOKENS of a channel, so only K is rounded twice in another direction
  - Token 0 is never coded alone; its block takes it when it completes, as in R. Blocks complete at (n - 128) // 128 in ALL rows, so arms differ in one thing. A block's encoder is hput / fq unchanged; src says whether it is given the ring (stored values, the exact ones are gone) or a shadow ring of exact values kept only for this test
  - Prompt: read by the engine as in every arm (blocks 4 bit, its own tail exact); its tail is coded before the first written token. Prompt blocks come from exact values in every row
  - Checks, bits: ring = code of the shadow, kept tokens and token 0 = shadow, number of changed tokens = formula; stored block = fq of what it was given. The first attention layer lies above state layers only, so with given texts its K, V are R's in every row: crc of its blocks must be R's in W0x, W16, Y16
OUT.w175.npz: nb [row, cached tokens, 2] = recent tokens stored exact / coded; by = real bytes of the row (state + recent + blocks; the driver's own ledger still charges the window of 8,388,608); err [row, K V, 2] = squared error and energy of the token code; blk = the same of the completed blocks against the exact values; crc [row, block, 2] = first attention layer's K, V blocks
usage: joint175.py --spec S --out O | joint175.py cpu175 (needs specs/c175.json); records of tap157.py as joint158.py"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
EXTRA='''
WN=[x['meta'].get('win') for x in SPEC['rows']];assert all(m is None or set(m)=={'keep','b','src'} and m['keep'] in(0,128) and m['b'] in(2,3,4,16) and m['src'] in('stored','exact') and x['meta']['j']=='HkR' for m,x in zip(WN,SPEC['rows']))
class W5: sh={};m={};err=blk=nb=by=crc=None;look=0
TOK=lambda b:2*8*H*(D*b//8+(D//128*4 if b<16 else 0))      # bytes of a recent token, K + V of 8 layers: codes + two 16-bit numbers a group of 128
def tcode(x,b): return FQ(x,'V',b)
def w5_build(eng,N):
    dev=eng.dev;f=lambda *s,t=torch.float64:torch.zeros(*s,dtype=t,device=dev);W5.sh={(i,o):f(N,H,EF.W,D,t=BF) for i in eng.att for o in 'KV'};W5.err=f(N,2,2);W5.blk=f(N,2,2);W5.m={}
    for k,b in sorted({(m['keep'],m['b']) for m in WN if m}): W5.m[k,b]=torch.tensor([bool(m) and (m['keep'],m['b'])==(k,b) for m in WN]+[False]*(N-len(WN)),device=dev)
    e=J.by.shape[1];W5.nb=np.zeros((N,e,2),np.int16);W5.by=np.zeros((N,e),np.int64);W5.crc=np.zeros((N,e//128+1,2),np.uint32);W5.a0=eng.att[0];[tcode(torch.zeros(1,H,D,dtype=BF,device=dev),b) for b in(2,3,4)]
    print(f'[w175] recent KV: {[(x["meta"]["arm"],m) for x,m in zip(SPEC["rows"],WN) if m][:8]}; bytes of a recent token at 2, 3, 4, 16 bit {[TOK(b) for b in(2,3,4,16)]}',flush=True)
def w5_write(Ly,done,lens,n):
    """lens = position of the token the engine has just put into the ring"""
    dev=Ly.wk.device;a=torch.arange(n,device=dev);q=lens[:n].long();d=done[:n].long()
    for z,(o,w) in enumerate((('K',Ly.wk),('V',Ly.wv))):
        p=q%EF.W;W5.sh[Ly.li,o][a,:,p]=w[a,:,p]
        for k in sorted({k for k,_ in W5.m}):
            t=q-k;ok=(t>=1)&(t>=d);p=t.clamp_min(0)%EF.W;x=w[a,:,p];y=x
            for (k_,b),m in W5.m.items():
                if k_==k: u=m[:n]&ok;c=tcode(x,b);y=torch.where(u[:,None,None],c,y);W5.err[:n,z].add_(torch.stack([(c.float()-x.float()).square().sum((1,2)),x.float().square().sum((1,2))],-1)*u[:,None])
            w[a,:,p]=y
att0=attend
def attend(qr,Ly,meta,done,lens,sc,nsp_in): w5_write(Ly,done,lens,qr.shape[0]);return att0(qr,Ly,meta,done,lens,sc,nsp_in)
def w5_start(s,sl):
    """before the first written token: the prompt's tail"""
    for r,m in enumerate(WN):
        n=int(sl.lens[r]);assert n==len(J.rows[r]['prompt_ids'])
        for i in s.att:
            for o,w in(('K','wk'),('V','wv')):
                x=getattr(sl.cache.layers[i],w)[r];W5.sh[i,o][r].copy_(x)
                if m: p=torch.arange(max(1,sl.done.get(r,0)),max(1,sl.done.get(r,0),n-m['keep']),device=s.dev)%EF.W;x[:,p]=tcode(x[:,p],m['b']) if len(p) else x[:,p]      # a prompt may leave no tail to code (smoke r2517)
def split(r,n,d): m=WN[r];c=max(0,n-m['keep']-max(1,d)) if m else 0;return n-d-c,c
def w5_look(s,sl):
    """what is stored, before a block is made of it"""
    for r,L in J.led.items():
        if sl.items[r] is None: continue
        n=int(sl.lens[r]);d=sl.done.get(r,0)
        if not(n%512==0 or CHK and(n%16==0 or n%128 in(1,127) or J.nst<=64)): continue
        m=WN[r];q=torch.arange(d,n,device=s.dev);p=q%EF.W;e,c=split(r,n,d);k=(q>=max(1,d))&(q<n-m['keep']) if m else torch.zeros_like(q,dtype=torch.bool);ch=torch.zeros_like(k);ok=int(k.sum())==c and len(q)==e+c<=EF.W
        for i in s.att:
            for o,w in(('K','wk'),('V','wv')):
                g,x=getattr(sl.cache.layers[i],w)[r][:,p],W5.sh[i,o][r][:,p];y=torch.where(k[None,:,None],tcode(x,m['b']),x) if m else x;ok&=torch.equal(g,y);ch|=(g!=x).any(2).any(0)
                if c and m['b']<16: v=g[:,k].float().reshape(-1,128)[::17].sort(-1)[0];ok&=int((v[:,1:]!=v[:,:-1]).sum(-1).max())+1<=2**m['b']
        if m and m['b']<16: ok&=torch.equal(ch,k)
        else: ok&=not bool(ch.any())
        W5.look+=1;tally('recent KV '+('of a row with an exact window = what the engine wrote' if not m else f'{m}: stored = its own code, kept tokens and token 0 exact, count of coded tokens = formula')+', bits',0,ok);ok or J.bad.append(('recent KV',r,n,d,e,c,int(ch.sum())))
def w5_put(s,sl,r,k,p,L):
    """new blocks from k on: the unchanged encoder hput on the ring or on the exact shadow"""
    m=WN[r]
    for z,(o,w) in enumerate((('K','wk'),('V','wv'))):
        for i in s.att:
            e=W5.sh[i,o][r][:,p];X=e if m and m['src']=='exact' else getattr(sl.cache.layers[i],w)[r][:,p];c=CHK or r==0 or bool(m) and k%16==0
            hput(r,i,o,k,X,L.wn,c);nb=len(p)//128;g=oget(i,r,o,k,k+nb);W5.blk[r,z]+=torch.stack([(g.float()-e.float()).square().sum(),e.float().square().sum()])
            if i==W5.a0:
                for b in range(nb): W5.crc[r,k+b,z]=zlib.crc32(g[:,128*b:128*b+128].contiguous().view(torch.uint8).cpu().numpy())
def w5_led(sl,r,n,L):
    e,c=split(r,n,int(sl.done[r]));W5.nb[r,n]=e,c;W5.by[r,n]=L.now()-WIN+e*TOK(16)+(c*TOK(WN[r]['b']) if c else 0)
def w5_finish(out):
    e,b=W5.err.cpu().numpy(),W5.blk.cpu().numpy();A=[x['meta']['arm'] for x in J.rows];W5.look or J.bad.append('recent KV was never looked at')
    np.savez_compressed(out+'.w175.npz',rids=[x['rid'] for x in J.rows],arms=A,win=[json.dumps(m) for m in WN],nb=W5.nb,by=W5.by,err=e,blk=b,crc=W5.crc,look=W5.look);f=lambda v,a:[round(float(v[[r for r,q in enumerate(A) if q==a],z,0].sum()/max(v[[r for r,q in enumerate(A) if q==a],z,1].sum(),1e-30)),6) for z in(0,1)]
    print(f'[w175] looked at {W5.look} times; squared error over energy [K, V] of the token code',{a:f(e,a) for a in dict.fromkeys(A)},'of completed blocks against exact values',{a:f(b,a) for a in dict.fromkeys(A)},flush=True)
'''
def text():
    import joint158;s,F=joint158.text()
    for a,b in(("CPUT=sys.argv[1:]==['cpu158'];CPS='c158'","CPUT=sys.argv[1:]==['cpu175'];CPS='c175'"),("import cpu158;cpu158.go(","import cpu175;cpu175.go("),
        ("o=attend(q,Ly,","o=att0(q,Ly,"),      # kcheck only reads
        ("# ---------------------------------------------------------------- driver\n",EXTRA+"# ---------------------------------------------------------------- driver\n"),
        ("    def pack(s,sl):\n        ev={}\n","    def pack(s,sl):\n        w5_look(s,sl);ev={}\n"),
        ("                p=torch.arange(k*128,a1*128,device=s.dev)%EF.W\n","                p=torch.arange(k*128,a1*128,device=s.dev)%EF.W\n                if L.h: w5_put(s,sl,r,k,p,L)\n"),
        ("                    if L.h: [hput(r,i,role,k,getattr(sl.cache.layers[i],w)[r][:,p],L.wn,CHK or r==0) for i in s.att];continue\n","                    if L.h: continue\n"),
        ("assert len(L.slot)+L.nd==L.a;J.last[r]=n\n","assert len(L.slot)+L.nd==L.a;J.last[r]=n;w5_led(sl,r,n,L)\n"),
        ("if not J.nst: start(eng,sl)\n","if not J.nst: start(eng,sl);w5_start(eng,sl)\n"),
        ("        eng.prefill,eng.step=prefill,step;return eng,ctx\n","        w5_build(eng,EF.MF);eng.prefill,eng.step=prefill,step;return eng,ctx\n"),
        ("def finish(out):\n","def finish(out):\n    w5_finish(out)\n")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__':
    _t,__file__=text();__name__='joint175_driver'
    exec(compile(_t,'joint175(joint158.py)','exec'),globals());__name__='__main__';import joint158;_w=joint158.wrap(globals())
    if CPUT: import cpu175;cpu175.go(sys.modules['__main__'])
    else: main();assert _w.T.done

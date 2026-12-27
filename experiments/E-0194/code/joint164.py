"""joint164.py (step 164): joint161.py's driver (plan A2, U8 + U8a, extra loss A2F; its text through its own text(), nothing is edited) with a KV WIDTH PER KV HEAD. A KV unit = the K or the V of one of the 4 KV heads of one of the 8 attention layers = 64 units, no block and no token position in a decision
  Tab row meta.tab = [[n, {"s": [[x, ..], ..], "l": [["K" | "V", layer 0..7, head 0..3, width], ..]}], ..]; s as in joint161.py. l: at n cached tokens EVERY stored block of that unit goes to the width (4 > 3 by drv3.merge3, 3 > 2 by the signed code with slope one, 4 > 2 both in turn: hdown's own functions),
         the block that was completed at n too (written at the old width first), and every later block of the unit is written at the new width: 4, 3 bit drv3.fq, 2 bit the signed code of the exact values (as arm S). Several units at one token: one after the other, the result does not depend on the order
         "via3": 1 in any entry = later 2-bit blocks are written at 3 bit and lowered at once, as the block arms do it (only for the comparison with them)
       A row whose table has a key l is of this kind and may not name a block (k, new); a table without l is joint161.py's row, unchanged
  Unit number u = 32 (V) + 4 layer + head. BYTES of a finished 128-token block of one unit: 4 bit 17,408, 3 bit 13,312 (codes 128 x 256 w / 8 + 1,024 for min and max), signed 2 bit K 9,472, V 9,216 (codes 8,192 + 1,280 / 1,024). x 64 = 1,114,112 | 851,968 | 598,016 of the block arms
  Values lie in the BF16 arena (true bytes in the ledger), as in joint161.py
OUT.u164.npz: at [row, unit, 2] cached tokens at which the unit went to 3 / to 2 bit (-1 never); ucrc [row, blocks, unit] crc32 of what the unit stores after the step that completed the block (with --tap and J157_CRC=1). OUT.j107.npz of such a row: pw = [units at 4, 3, 2 bit], n2 = finished blocks x units at 2 bit
usage: joint164.py --spec S --out O [--tap] | joint164.py cpu164 (needs specs/c164.json)"""
import os,sys
KVB=lambda role,w:17408 if w==4 else 13312 if w==3 else dict(K=9472,V=9216)[role]
UN=[f'{r}{l}.{h}' for r in 'KV' for l in range(8) for h in range(4)]
num=lambda role,l,h:32*(role=='V')+4*l+h
def unitrow(Row,c1,c2,WIN):
    """ledger of a row whose KV widths are per unit"""
    class Unit(Row):
        def __init__(s,nb,M,p,tab):
            s.tab={int(n):dict(e) for n,e in tab};assert len(s.tab)==len(tab) and all((n%128==0 and n>=256 and n>p) or n==p for n in s.tab) and all(set(e)<={'s','l','via3'} for e in s.tab.values()),('table',p,sorted(s.tab))
            s.via3=any(e.get('via3') for e in s.tab.values());s.unit=True;s.u=[4]*64;s.wu=list(s.u);s.ut=[[-1,-1] for _ in s.u];s.p=p;s.sb=96+sum(c1);s.at={};s.cv=[];s.ncv=0;Row.__init__(s,'Tab',nb,M,p);assert s.x and s.h
        def now(s): return s.sb+WIN+len(s.b)*sum(KVB('KV'[i//32],w) for i,w in enumerate(s.u))
        def n2(s): return len(s.b)*s.u.count(2)
        def pws(s): return [s.u.count(4),s.u.count(3),s.u.count(2)]+[0]*5
        def act(s,n):
            """-> s.ev: [(role, layer, heads, width)], heads of one layer and role with the same step together"""
            e=s.tab.pop(n,{});s.cv=[list(g) for g in e.get('s',[])];q={}
            for role,l,h,w in e.get('l',[]):
                i=num(role,l,h);assert role in('K','V') and 0<=l<8 and 0<=h<4 and w in(2,3) and s.u[i]>w,('KV unit cannot go there',n,role,l,h,w,s.u[i])
                while s.u[i]>w: s.u[i]-=1;s.ut[i][3-s.u[i]]=n;q.setdefault((s.u[i],role,l),[]).append(h);s.log.append((n,i,s.u[i]))
            s.ev=[(role,l,sorted(h),w) for (w,role,l),h in sorted(q.items(),key=lambda v:(-v[0][0],v[0][1],v[0][2]))];s.b=[max(s.u)]*len(s.b)
            for x in(x for g in s.cv for x in g): assert 0<=x<768 and x not in s.at,('state head goes down once',n,x);s.at[x]=n;s.sb+=c2[x]-c1[x]
            s.ncv+=len(s.cv)
            if s.x and len(s.at)==768: s.x=False;s.sx=n
            s.first=s.first or (n if 2 in s.u else None)
        def add(s,k,n): assert k==1 and n%128==0;s.wu=list(s.u);s.wn=None;s.b.append(max(s.u));s.slot.append(s.a);s.a+=1;s.act(n);return []
        def where(s): return [[32*q+h in s.at for h in range(32)] for q in range(24)]
    return Unit
def both(Tab,Unit): return lambda nb,M,p,tab:(Unit if any('l' in e for _,e in tab) else Tab)(nb,M,p,tab)
# in the driver's own names, before its section 'driver'
CODE='''
def pad8(U,ks): m=len(ks);return (U,ks) if m==8 else (torch.cat([U,U[:1].expand(8-m,*U.shape[1:])]),ks+ks[:1]*(8-m))      # always 8 at once, as the block arms' 8 layers: the same product of matrices, the same last digits
def uput(i,r,role,b,Y,hs):
    x=ova(i,role)[r];s=slice(b*128,b*128+Y.shape[1])
    for h in hs: x[(h,slice(None),s) if role=='K' else (h,s)]=Y[h].T if role=='K' else Y[h]
def udown(s,r,role,l,hs,w,b0,b1,chk):
    """heads hs of layer l's K or V, blocks b0 .. b1 - 1, one width down to w from their stored values. All 4 heads are coded together, only hs are written"""
    if b0==b1: return
    i=s.att[l];X=oget(i,r,role,b0,b1).clone();n=b1-b0
    if w==2:
        U=X.reshape(H,n,128,D).transpose(0,1);ks=[key(r,i,role,b) for b in range(b0,b1)];Y=[]
        for a in range(0,n,8): V,q=pad8(U[a:a+8],ks[a:a+8]);Y.append(enc(V,role,q,slope1f)[:min(8,n-a)])
        Y=torch.cat(Y).transpose(0,1).reshape(H,n*128,D)
    else: Y=FQ(MG(X,role),role,w).to(BF)
    al=lambda:{(j,o):oget(j,r,o,0,len(J.led[r].slot)).clone() for j in s.att for o in 'KV'};old=al() if chk else None;uput(i,r,role,b0,Y,hs);u,v=X[hs].float(),Y[hs].float();q=J.pq.setdefault((J.led[r].j,role,w),torch.zeros(3,device=X.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
    if CHK:
        ok=True
        for b in range(b0,b1): t=slice((b-b0)*128,(b-b0)*128+128);z=J.sh[r,i,role,b];ok&=torch.equal(X[:,t],z);z=z.clone();z[hs]=Y[hs][:,t];J.sh[r,i,role,b]=z
        tally(f'KV unit, stored {role} before a lowering = what was written last',0,ok);ok or J.bad.append(('KV unit chain',r,role,l,hs,b0))
    if chk:
        t=slice(b0*128,b1*128);old[i,role][hs,t]=Y[hs];new=al();ok=all(torch.equal(old[k],new[k]) for k in old);tally(f'KV unit to {w} bit {role}: stored = coded values; every other head, layer, role and block of the row as before, bits',rel(Y[hs],X[hs]),ok)
        if w==2: z=direct(X.reshape(H,n,128,D).transpose(0,1),role,ks).transpose(0,1).reshape(H,n*128,D);e=rel(Y[hs],z[hs]);tally(f'KV unit 3 -> 2 bit {role}: distance from kvarn.signed of the same values (slope one)',e);ok&=bool(e<.5)
        else: g=Y[hs].transpose(1,2) if role=='K' else Y[hs];g=g.reshape(-1,128)[::7].sort(-1)[0];ok&=int((g[:,1:]!=g[:,:-1]).sum(-1).max())+1<=2**w
        ok or J.bad.append(('KV unit lowering',r,role,l,hs,b0,w))
def unew(s,r,role,b,X,L,chk):
    """a new block of all layers: X [layers][heads, 128, D] exact -> every head at its unit's width"""
    A=len(s.att);o=32*(role=='V');W=[[L.wu[o+4*l+h] for h in range(H)] for l in range(A)];W=[[3 if w==2 and L.via3 else w for w in q] for q in W];U=torch.stack(X);assert U.shape==(A,H,128,D) and A==8;S=enc(U,role,[key(r,i,role,b) for i in s.att],None) if any(2 in q for q in W) else None
    for l,i in enumerate(s.att):
        Y=None
        for w in sorted(set(W[l])):
            z=S[l] if w==2 else FQ(X[l],role,w).to(BF)
            Y=z.clone() if Y is None else torch.where(torch.tensor([q==w for q in W[l]],device=z.device)[:,None,None],z,Y)
        oput(i,r,role,b,Y)
        if CHK: assert (r,i,role,b) not in J.sh;J.sh[r,i,role,b]=Y.clone()
        if chk: g=oget(i,r,role,b,b+1);tally(f'KV units, new block {role}: stored = its codes at each head\\'s width',rel(g,X[l]),torch.equal(g,Y));torch.equal(g,Y) or J.bad.append(('KV units, new block',r,i,role,b))
    if chk and S is not None: e=rel(S,direct(U,role,[key(r,i,role,b) for i in s.att]));tally(f'KV units, new 2-bit block {role}: distance from kvarn.signed of the exact block',e);e<.02 or J.bad.append(('KV units, signed code',r,role,b,float(e)))
def down(s,r,L,chk):
    if not getattr(L,'unit',False): [hdown(s,r,z,w,chk) for z,w in L.ev];return
    for role,l,hs,w in L.ev: udown(s,r,role,l,hs,w,0,len(L.b),chk)
    if L.via3 and 2 in L.wu:      # new 2-bit blocks by way of 3 bit: units that were at 2 bit before this block came
        for role in 'KV':
            for l in range(8): h=[h for h in range(H) if L.wu[32*(role=='V')+4*l+h]==2];h and udown(s,r,role,l,h,2,len(L.b)-1,len(L.b),chk)
'''
def save(out,J):
    import numpy as np
    if any(getattr(l,'unit',False) for l in J.led.values()): np.savez_compressed(out+'.u164.npz',at=np.array([J.led[r].ut if getattr(J.led[r],'unit',False) else [[-1,-1]]*64 for r in range(len(J.rows))]),units=UN,ucrc=X.crc if X.crc is not None else np.zeros(0))
class X: crc=None
def text():
    import joint161;s,F=joint161.text();a="CPUT=sys.argv[1:]==['cpu161'];CPS='c161'";d="[hdown(s,r,z,w,CHK or r==0) for z,w in L.ev]"
    for a,b,k in((a,"CPUT=sys.argv[1:]==['cpu164'];CPS='c164'",1),("import cpu161;cpu161.go(","import cpu164;cpu164.go(",1),("joint158 as D158","joint158 as D158,joint164 as D164",1),("_c[0]=D158.tabrow(Row,c1,c2,WIN,HB)","_c[0]=D164.both(D158.tabrow(Row,c1,c2,WIN,HB),D164.unitrow(Row,c1,c2,WIN));assert all(sum(D164.KVB(o,w) for o in 'KV')*32==HB('Tab',w) for w in(2,3,4)),'bytes of a KV unit'",1),
        ("[hdown(s,r,z,w,CHK or r==0) for z,w in L.ev]","down(s,r,L,CHK or r==0)",2),("                    if L.h: [hput(","                    if getattr(L,'unit',False): unew(s,r,role,k,[getattr(sl.cache.layers[i],w)[r][:,p] for i in s.att],L,CHK or r==0);continue\n                    if L.h: [hput(",1),
        ("J.pw[r,n]=L.w if L.j=='PMK' else ","J.pw[r,n]=L.w if L.j=='PMK' else L.pws() if getattr(L,'unit',False) else ",1),("# ---------------------------------------------------------------- driver\n",CODE+"# ---------------------------------------------------------------- driver\n",1),("def finish(out):\n    xl_finish(out)\n","def finish(out):\n    D164.save(out,J);xl_finish(out)\n",1)): assert s.count(a)==k,(s.count(a),a);s=s.replace(a,b)
    return s,F
def wrap(g):
    """records of tap157.py, crc of every state head (joint158.wrap) + crc of every KV unit"""
    import joint158,tap157,numpy as np;w=joint158.wrap(g);old=tap157.stored
    def stored(sl,live):
        old(sl,live);J=g['J'];D=sys.modules.get('joint164',sys.modules[__name__]);
        if D.X.crc is None: D.X.crc=np.zeros((*tap157.T.crc.shape[:2],64),np.uint32)
        for r in live:
            n=int(sl.lens[r]);b=(n-128)//128
            if n%128 or b<1: continue
            for l,i in enumerate(sorted(J.ov)):
                for o in 'KV':
                    x=g['oget'](i,r,o,0,b)
                    for h in range(4): D.X.crc[r,b,D.num(o,l,h)]=tap157.crc(x[h])
    tap157.stored=stored;return w
if __name__=='__main__':
    TAP='--tap' in sys.argv
    if TAP: sys.argv.remove('--tap')
    _t,__file__=text();_W=wrap;__name__='joint164_driver'
    exec(compile(_t,'joint164(joint144.py)','exec'),globals());__name__='__main__'
    if TAP: _w=_W(globals())
    if CPUT: import cpu164;cpu164.go(sys.modules['__main__'])
    else:
        main()
        if TAP: assert _w.T.done

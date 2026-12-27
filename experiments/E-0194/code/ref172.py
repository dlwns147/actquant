"""ref172.py --spec S --out O: step 172, baseline PM-KVQ (2505.18610) with the widths 4 > 3 > 2 on a state that stays at 8 bit + PW (user 12-27: 'state 8비트 고정에 PMKVQ 4 3 2'). = ref144.py's text (8-bit state, one store) of E-0198/code/joint140h.py (arm kind PMK, neither file edited) with the ladder changed:
  every layer owns nb x (bytes of a block at its final width); its new blocks come in at the layer's width; when its stored blocks pass that memory the WHOLE layer goes one bit down, 4 > 3 > 2 (PM-KVQ: 16 > 8 > 4 > 2). Quantizer PM-KVQ's: min / max, groups of 128, first token exact
  one bit down = right shift of the stored code read at the middle of the two merged levels (their 'equivalent right shift' for one bit; a fresh min / max rounding of 16 levels to 8 pushes values outward, slope 1.06)
  prompt read at 4 bit (theirs 16). Ledger charges the whole 8-bit state: spec ledger_state = real = 14,598,240"""
import os,sys
H=os.path.dirname(os.path.abspath(__file__));s=open(os.path.join(H,'ref144.py')).read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
R=[("and LS==PB;","and LS==SPEC['real'];"),("s.w=[16]*8;","s.w=[4]*8;"),("nb*PQB[16]<=min","nb*PQB[4]<=min"),("s.w[z]//=2","s.w[z]-=1"),("T1=2*8*H*D*2;","T1=2*8*H*D*2;PQB[3]=106496;"),("role,0,X,16,CHK or r==0","role,0,X,4,CHK or r==0"),("['w']=16 if j[r]=='PMK'","['w']=4 if j[r]=='PMK'"),("y=pm0(x,role,w,True);oput(i,r,role,0,y);u,v=","y=down1(x,role,w);oput(i,r,role,0,y);u,v="),
("def pmput(r,i,role,b,X,w,chk):",'''def down1(x,role,w):
    """stored values of w + 1 bit [heads, n, D] -> w bit: neighbouring levels to their middle; token 0 stays exact and outside the groups"""
    L=2**(w+1);Z=x.clone();Z[:,0]=Z[:,1];t=(Z.transpose(1,2) if role=='K' else Z).float();g=t.reshape(*t.shape[:-1],-1,128);lo,hi=g.amin(-1,keepdim=True),g.amax(-1,keepdim=True);u=((hi-lo)/(L-1)).clamp_min(1e-10)
    y=(((g-lo)/u).round().clamp(0,L-1).div(2,rounding_mode='floor')*2+.5)*u+lo;y=y.reshape(t.shape);y=FQ((y.transpose(1,2) if role=='K' else y).contiguous().to(x.dtype),role,w);y[:,0]=x[:,0];return y
def pmput(r,i,role,b,X,w,chk):''')]
sub("all(x['meta']['j']=='HKs' for x in rows)","all(x['meta']['j']=='PMK' for x in rows)")
sub("if os.environ.get('REF144')","for a_,b_ in R172: rep(a_,b_)\nif os.environ.get('REF144')")
exec(compile(s,os.path.join(H,'ref144.py'),'exec'),dict(globals(),__file__=os.path.join(H,'ref144.py'),R172=R))

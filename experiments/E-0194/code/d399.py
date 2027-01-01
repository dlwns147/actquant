"""d399.py (step 399 d): d371.py's plain codec (nearest level at every width, no dither at 2 bit, no read-shaped rounding) for the program that knows the write rule a row (fuse300.py = kern207 for 'each', kern300 for 'fill'). Called by go399.py before the kernels take over. Only through k399d.sh (E371_PLAIN=1, E190_LAM=0)
 kernels  every launch of both rules gets lam = 0, dm = 0; torch decodes and fits, grouped cuts (cut346.encode): d371.torch2, d371.cuts
 end      counted from the launches' own arguments, printed at exit: with a dither must be 0, at 2 bit > 0 where a spec goes there"""
import atexit,d371
N=dict(launches=0,two_bit=0,dither=0)
def on(Z):
    if 'old' in N: return
    d371.need();N['old']=old=Z.Q.launches
    def launches(L,d,inp,o,S,Y,mode,at,ks,tt,ly,co,cs,kap,tau,ut,st,lam,dm,*a,**k):
        if 'cut' not in N: N['cut']=1;d371.cuts()      # cut346 imported only now: before the engine it breaks the engine's import order (r5199)
        r=old(L,d,inp,o,S,Y,mode,at,ks,tt,ly,co,cs,kap,tau,ut,st,0.,0,*a,**k)
        for q in r: c=q[3];N['launches']+=1;N['two_bit']+=c.get('BC')==2;N['dither']+=c.get('DM',0)!=0
        return r
    Z.Q.launches=launches;d371.torch2();atexit.register(lambda: print('[d399] plain codec, both write rules: launches %(launches)d, at 2 bit %(two_bit)d, with a dither %(dither)d'%N,'; encodes of fits',d371.N['fits'],', grouped cuts',d371.N['cuts'],flush=True))
    print('[d399] nearest level at every width, no dither, no read-shaped rounding, in both write rules',flush=True)

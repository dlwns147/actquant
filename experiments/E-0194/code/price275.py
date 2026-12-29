"""price275.py (step 275) = price179h.py, KV prices taken at another operating point: the reference run (where the gradient is taken) holds ALL stored KV at KREF = 3 or 2 bit instead of 4.
WHY  X prices every downgrade once, with everything else at 4 bit; a unit goes 3 > 2 when most others are at 3 or 2 already (round i5: Codex and Gemini apart). price103 allows 3, 4, 16 only: 2 is let in here; its reference is the DEPLOYED 2-bit code (4 > 3 > 2 by the engine's conversion), 3 likewise 4 > 3
usage  as price179h.py (env KREF=3|2 STATE=0 KVSIGN=1 KVC=KIVI179 S SEED)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);R=int(os.environ['KREF']);assert R in(2,3,4)
t=open(os.path.join(HERE,'price179h.py')).read();a="if n_=='__main__': check(";assert t.count(a)==1;exec(compile(t[:t.index(a)],'price179h(275)','exec'),globals())
_on4=on4
def offs(x,first):
    n=x.shape[3]//128*128;j=torch.arange(n,device=x.device);o=[]
    for y,r in zip(x.split(1),'KV'):
        z=y[0][:,:,:n].bfloat16();c=ourc9(z,r,16,4)
        if R<4: c=ourc9(c,r,4,R)
        o.append(((c.to(y)-z.to(y))*keep(j,first))[None])
    return torch.cat(o)
def chk(): assert KVC=='KIVI179' and KREF==R and HOR%128==0 and all(s%128==0 and s>=256 for s in SS)
if __name__=='__main__': main()

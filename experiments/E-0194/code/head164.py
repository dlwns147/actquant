"""head164.py (host, numpy): the split of a measured state group over its single heads, and the halves of the test of that split
  head164.py          writes halves164.json beside this file and prints the groups' spreads
SCORE of a head, accuracy free: p103's I (conversion + later writes at the head's LAST width of plan A2, mean of 32 texts x 3 switch times), the number that ranked the groups (forks158.build). share_i = I_i / sum of I over its group (sums to 1); a head's damage curve = share_i x the group's measured curve: same shape in delay for all heads of a group
WHAT WOULD SHOW IT WRONG: a group's heads sorted by I / freed byte, cut at half of its bytes: 'lo' (cheap) and 'hi' (dear). The split says hi / lo = ratio of their sums of I. FORK TEST: both halves on the same withheld text, one event; hi has to do more damage than lo"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);HF=os.path.join(HERE,'halves164.json')
def scores(F,U):
    """I of the 768 heads at their last width, freed bytes; F = forks158 for A2, U = its units"""
    w=np.array(U['width']);f=np.array([F.cost(8)-F.cost(int(v)) for v in w]);I=np.concatenate([np.load(F.D+f'E-0191/out/f/p103_KIVI_s0_{k}.npz')['st_I'] for k in('0-8','8-16','16-24','24-32')]).sum(-1).mean((0,1)).reshape(768,5)
    return I[np.arange(768),[{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w]],f
def build():
    import as161;F=as161.load('forks158');U=F.units();I,f=scores(F,U);o=[]
    for g in U['groups']:
        h=np.array([32*a+b for a,b in g['heads']]);h=h[np.argsort(I[h]/f[h],kind='stable')];c=np.cumsum(f[h])-f[h]/2;m=c<f[h].sum()/2;q={}
        for k,s in(('lo',m),('hi',~m)): x=np.sort(h[s]);q[k]=dict(name=g['name']+k,heads=[[int(v)//32,int(v)%32] for v in x],bytes=int(f[x].sum()),score=float(I[x].sum()))
        assert g['bytes']==q['lo']['bytes']+q['hi']['bytes'] and (I[h]>=0).all();o.append(dict(g=g['name'],**q,forecast=q['hi']['score']/q['hi']['bytes']/max(q['lo']['score']/q['lo']['bytes'],1e-300)))
    return dict(groups=o,score={str(int(h)):float(I[h]) for h in np.nonzero(f)[0]},freed={str(int(h)):int(f[h]) for h in np.nonzero(f)[0]})
if __name__=='__main__':
    H=build();json.dump(H,open(HF,'w'))
    for g in H['groups']: print(g['g'],'heads',len(g['lo']['heads']),len(g['hi']['heads']),'bytes',g['lo']['bytes'],g['hi']['bytes'],f"dear / cheap per byte, forecast {g['forecast']:.2f}")

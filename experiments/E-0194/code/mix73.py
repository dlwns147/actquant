"""mix73.py: mix70.py unchanged + the production sampler's conditional chance of </think> at every token (after top-k, top-p), forced tokens included -> OUT.cp.npz: per rid an array over generated tokens, first call = token 1"""
import sys,os,runpy,numpy as np,torch
D=os.path.dirname(os.path.abspath(__file__))
import cmp191,engine98t as ET   # cmp191 first: it sets the engine's paths and settings as mix70 does
TE=248069;R={};c0=ET.Sampler.__call__
def call(s,lg,rows):
    assert s.ok; S=lg.float().reshape(lg.shape[0],-1);tv,ti=torch.topk(S,s.K,-1);a=torch.softmax(tv,-1).flip(-1);rem=a.cumsum(-1)<=(1-s.TP);rem[:,-1]=False;pr=torch.softmax(torch.where((~rem).flip(-1),tv,float('-inf')),-1);c=(pr*(ti==TE)).sum(-1).cpu().tolist()
    for r,x in enumerate(rows):
        if x is not None: R.setdefault(x[0]['x']['rid'],[]).append((x[1],c[r]))
    return c0(s,lg,rows)
ET.Sampler.__call__=call
o=sys.argv[sys.argv.index('--out')+1];runpy.run_path(os.path.join(D,'mix70.py'),run_name='__main__')
np.savez(o+'.cp.npz',**{k:np.array(v,np.float64) for k,v in R.items()});print('[mix73] rows',len(R),flush=True)

"""mix76.py: mix70.py unchanged + a fixed amount W76 (env, nat) added to the logits of 'Wait' (13784) and ' Wait' (13428) before the production sampler, while the row's thinking is open. W76=0 = unchanged sampler. Step 76"""
import sys,os,runpy,torch
D=os.path.dirname(os.path.abspath(__file__))
import cmp191,engine98t as ET
W=float(os.environ['W76']);TE=248069;c0=ET.Sampler.__call__;C=[0,0,0]
def call(s,lg,rows):
    if not W: return c0(s,lg,rows)
    L=lg.float().reshape(lg.shape[0],-1).clone();op=[]
    for r,x in enumerate(rows):
        if x is None: continue
        i=x[0];g=i.get('_gen',[]);k=i.get('_w76',(0,False))
        if not k[1]: k=(len(g),TE in g[k[0]:]);i['_w76']=k
        C[0]+=1;C[1]+=not k[1]
        if not k[1]: op.append(r)
    if op: o=torch.tensor(op,device=L.device);L[o,13784]+=W;L[o,13428]+=W
    out=c0(s,L,rows);C[2]+=sum(t in(13784,13428) for t in out if t is not None);return out
ET.Sampler.__call__=call
runpy.run_path(os.path.join(D,'mix70.py'),run_name='__main__');print('[mix76] bias',W,'row-steps',C[0],'thinking open',C[1],'Wait drawn',C[2],flush=True)

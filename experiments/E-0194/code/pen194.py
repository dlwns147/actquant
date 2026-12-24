"""pen194.py = br190.py (rsr rows) / br185.py (exact rows) with the model card's presence penalty: PEN (env, 1.5) is taken off the logit of every token id this row has already GENERATED (OpenAI / vLLM definition: output tokens only, once per id, before temperature / top-k / top-p); 0 = unchanged sampler. The saved statistics stay those of the unpenalised logits. Env FPW=1: original BF16 weights (lib97.load(fp=True)) instead of W4 AWQ"""
import os,sys,torch
sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0190/code')
import br190 as BN
BR=BN.BR;PEN=float(os.environ.get('PEN','1.5'));FPW=os.environ.get('FPW')=='1';S0=BR.ET.Sampler;C=dict(n=0,hit=0)
class Pen(S0):
    def __call__(s,lg,rows):
        n=lg.shape[0];L=lg.float().reshape(n,-1)
        if PEN:
            if not hasattr(s,'m') or s.m.shape!=L.shape: s.m=torch.zeros(L.shape,dtype=torch.bool,device=L.device);s.own=[None]*n;s.k=[0]*n
            R,T=[],[]
            for r,x in enumerate(rows):
                if x is None: continue
                g=x[0].get('_gen',[]);
                if s.own[r] is not x[0]: s.m[r]=False;s.own[r]=x[0];s.k[r]=0
                R+=[r]*(len(g)-s.k[r]);T+=g[s.k[r]:];s.k[r]=len(g)
            if R: s.m[torch.tensor(R,device=L.device),torch.tensor(T,device=L.device)]=True
            C['n']+=1;C['hit']+=len(R);L=L-PEN*s.m
        return super().__call__(L,rows)
BR.ET.Sampler=Pen
if FPW: l0=BR.lib97.load;BR.lib97.load=lambda *a,**k:l0(fp=True)
if __name__=='__main__': print(f'[pen194] penalty {PEN} original weights {FPW}',flush=True);BN.main();print('[pen194] sampler calls',C['n'],'tokens entered',C['hit'],flush=True);assert not PEN or C['n']>0

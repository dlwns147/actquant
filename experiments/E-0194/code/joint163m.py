"""joint163m.py: memory record of joint163.py"""
import json,os,torch,packed98 as P
M=dict(load=0,base=0)
def start():
    i0=P.ArenaSlice.__init__
    def init(s,*a,**k):
        if torch.cuda.is_available(): M['load']=torch.cuda.max_memory_allocated();M['base']=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        i0(s,*a,**k)
    P.ArenaSlice.__init__=init
def end(out,J):
    g=2**30;c=torch.cuda.is_available();o=dict(store='packed' if hasattr(J.ov,'report') else 'BF16',load=M['load'],before_slice=M['base'],peak=torch.cuda.max_memory_allocated() if c else 0,reserved=torch.cuda.max_memory_reserved() if c else 0,rows=len(J.rows),T2=J.T2)
    if hasattr(J.ov,'report'): o.update(J.ov.report());J.ov.audit()
    json.dump(o,open(out+'.p163.json','w'));print(f'[p163] {o["store"]} store, {o["rows"]} rows x {o["T2"]} tokens: allocated before the slice {o["before_slice"]/g:.2f}, peak from there on {o["peak"]/g:.2f} GiB (model load {o["load"]/g:.2f})',flush=True)

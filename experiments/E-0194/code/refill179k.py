"""refill179k.py (step 179) = refill179.py, or --base refill179w.py (or env RF_BASE; both read at run time, not edited), with the driver on the PACKED KV store (pkv179k.py, attn179k.py). Usage, spec, outputs as the base: refill179k.py [--base refill179w.py] --driver joint179|joint179p|.. --spec S --out O
Any driver whose text went through win179.adapt() is taken. Rows kept by RF_SAVE: the store's files are part of the key"""
import os,sys,hashlib
_k=os.path.dirname(os.path.abspath(__file__));_m=__name__;_b=os.environ.get('RF_BASE') or 'refill179.py'
if '--base' in sys.argv: _i=sys.argv.index('--base');_b=sys.argv[_i+1];del sys.argv[_i:_i+2]
os.environ['RF_STORE']='packed179k'+hashlib.md5(b''.join(open(os.path.join(_k,f),'rb').read() for f in('pkv179k.py','attn179k.py'))).hexdigest()[:8]
__name__='refill179k_lib';__file__=os.path.join(_k,_b);exec(compile(open(__file__).read(),__file__,'exec'),globals());_x=text
if os.environ.get('RF_PROF'):      # where a step's time goes: from step RF_PROF on 40 plain steps, 20 under torch's profiler, 40 under cProfile; then stop. Only the loop's text changes, by a call before each step
    _s=_q[_q.index('def serve('):_q.index('def main185(')];_a='lg=eng.step(sl,toks,MF)';assert _s.count(_a)==1;exec(compile(_s.replace(_a,'_prof(RF.steps);'+_a),'serve + prof','exec'),globals())
    def _prof(n,S={}):
        import time,torch,cProfile,pstats;k=n-int(os.environ['RF_PROF'])
        if k not in(0,40,60,100): return
        torch.cuda.synchronize();t=time.time()
        if k==0: S['t']=t
        if k==40: print(f"[prof] {RF.MF} slots, step {n}: {(t-S['t'])*25:.1f} ms a step",flush=True);A=torch.profiler.ProfilerActivity;S['p']=torch.profiler.profile(activities=[A.CPU,A.CUDA]);S['p'].__enter__()
        if k==60: S['p'].__exit__(None,None,None);a=S['p'].key_averages();print('[prof] 20 steps, by time on the card\n'+a.table(sort_by='self_cuda_time_total',row_limit=22,max_name_column_width=60)+'\n[prof] by time on the host\n'+a.table(sort_by='self_cpu_time_total',row_limit=22,max_name_column_width=60),flush=True);S['c']=cProfile.Profile();S['c'].enable()
        if k==100: S['c'].disable();[pstats.Stats(S['c']).sort_stats(q).print_stats(35) for q in('tottime','cumtime')];sys.stdout.flush();raise SystemExit('stopped by RF_STOP (profile taken)')
def text(d): import pkv179k;t,F=_x(d);return pkv179k.adapt(t),F
__name__=_m
if __name__=='__main__': _z=_q[_q.index("if __name__=='__main__':"):];exec(compile(_z,'refill179k main','exec'),globals())

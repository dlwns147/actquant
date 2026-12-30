"""prof322.py ENGINE SPEC ROWS[,ROWS..] [TOKENS] (container): where a step of the batched packed engine goes. No text is generated: rows are admitted from SPEC, then put by hand at TOKENS cached tokens with the widths their plan has there
(codes are left as they are: the arithmetic and the launches are those of a real step, the values are not), writes in the queue staggered over the rows. Prints for each ROWS: ms a step, tok/s, kernels launched a step, GPU busy share (union of kernel times over wall), CPU time by part, torch peak"""
import sys,os,time,json,importlib,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));E=importlib.import_module(sys.argv[1]);n,RS=sys.argv[2],[int(x) for x in sys.argv[3].split(',')];T=int(sys.argv[4]) if len(sys.argv)>4 else 5500
J=json.load(open(E.A_+f'E-0191/specs/{n}.json'));model=E.load(J['model']);from torch.profiler import profile,ProfilerActivity as PA
@torch.no_grad()
def run(R):
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();X=[J['rows'][i%len(J['rows'])] for i in range(R)];e=E.Engine(model,J['model'],R,T+600,True)
    for r,x in enumerate(X):
        e.admit(r,x['prompt_ids'],x['id'],x['plan'])
        for t,c,*u in x['plan']['ev']:
            if t>T-len(x['prompt_ids']): break
            if c=='s': e.sw[u[0],r,u[1]]=u[2]
            else: e.kw[u[0],u[1],r,u[2]]=u[3]
        e.n[r]=T+7*r%128;e.pend[r]=r%9
    e.tw=e.sw.copy();e.lists(True,True);tok=[100]*R
    for _ in range(30): e.step(tok)                       # compile and warm
    torch.cuda.synchronize();t=time.time()
    for _ in range(60): e.step(tok)
    torch.cuda.synchronize();ms=(time.time()-t)/60*1e3
    with profile(activities=[PA.CPU,PA.CUDA]) as p:
        torch.cuda.synchronize();t=time.time()
        for _ in range(9): e.step(tok)
        torch.cuda.synchronize();w=(time.time()-t)*1e6
    ev=[(k.time_range.start,k.time_range.end) for k in p.events() if str(k.device_type).endswith('CUDA') and not k.is_user_annotation];ev.sort();b=0;z=-1
    for a,c in ev:
        if c>z: b+=c-max(a,z);z=c
    print(f'[prof] rows {R}: {ms:.1f} ms a step, {R/ms*1e3:.0f} tok/s, {len(ev)/9:.0f} GPU operations a step, GPU busy {b/w:.2f} (profiled step {w/9e3:.1f} ms), read pieces {sum(map(len,e.rl))}, KV pieces {sum(len(q) for a in e.kl for q in a)}, torch peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}, reserved {torch.cuda.max_memory_reserved()/2**30:.1f}',flush=True)
    if R==RS[0]: print(p.key_averages().table(sort_by='self_cpu_time_total',row_limit=25,max_name_column_width=60));print(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=25,max_name_column_width=60),flush=True)
    del e
for R in RS:
    try: run(R)
    except torch.cuda.OutOfMemoryError: print(f'[prof] rows {R}: out of memory',flush=True)
# parts by hand: wall clock of the Python side of each method, no synchronisation
print('[prof] DONE')

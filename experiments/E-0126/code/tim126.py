"""E-0126 p7 timing probe (E126_TIM=1): wraps eng.prefill, slice.join and the sampler per call with cuda sync; prints a breakdown every 20 calls."""
import time, torch, sched98t
_run = sched98t.run
T = dict(pre=0.0, join=0.0, n=0, ntok=0)


def run(s, items, B, Tmax, choose, **kw):
    cls = type(s); p0 = cls.prefill

    def pre(self, ids):
        torch.cuda.synchronize(); t = time.time(); r = p0(self, ids); torch.cuda.synchronize(); T['pre'] += time.time() - t; T['n'] += 1; T['ntok'] += len(ids)
        if T['n'] % 100 == 0: print(f"[e98t] tim126 n {T['n']} prefill fwd {T['pre'] / T['n'] * 1e3:.0f} ms/item join {T['join'] / T['n'] * 1e3:.0f} ms/item avg len {T['ntok'] / T['n']:.0f}", flush=True)
        return r
    cls.prefill = pre
    sc = s.slice_cls; j0 = sc.join

    import cProfile, pstats, io
    PR = cProfile.Profile()

    def join(self, r, c1, L):
        torch.cuda.synchronize(); t = time.time()
        if 100 <= T['n'] < 140: PR.enable()
        j0(self, r, c1, L)
        if 100 <= T['n'] < 140: PR.disable()
        torch.cuda.synchronize(); T['join'] += time.time() - t
        if T['n'] == 140:
            T['n'] += 1; o = io.StringIO(); pstats.Stats(PR, stream=o).sort_stats('cumulative').print_stats(22)
            import os; os.makedirs(os.environ['A126'] + '/p7', exist_ok=True); open(os.environ['A126'] + '/p7/prof_join.txt', 'w').write(o.getvalue())
    sc.join = join
    return _run(s, items, B, Tmax, choose, **kw)


sched98t.run = run

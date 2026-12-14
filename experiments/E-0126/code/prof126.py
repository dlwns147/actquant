"""E-0126 p4: run126.py + a torch.profiler window (kernel time by name) after E126_PROF_AT s, E126_PROF_S s long -> $E126_PROF_OUT.
usage: same argv as run126.py; the run goes on after the profile (use --window to end it)."""
import os, sys, threading, time, runpy
AT = float(os.environ.get('E126_PROF_AT', '150')); DUR = float(os.environ.get('E126_PROF_S', '3')); OUT = os.environ.get('E126_PROF_OUT', 'prof.txt')


def _prof():
    import torch
    from torch.profiler import profile, ProfilerActivity
    time.sleep(AT)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        time.sleep(DUR)
    ev = [e for e in p.key_averages() if e.device_time_total > 0]
    tot = sum(e.self_device_time_total for e in ev)
    with open(OUT, 'w') as f:
        f.write(f'window {DUR} s, total self device time {tot / 1e3:.1f} ms\n')
        for e in sorted(ev, key=lambda e: -e.self_device_time_total)[:60]:
            f.write(f'{e.self_device_time_total / 1e3:10.2f} ms {100 * e.self_device_time_total / max(tot, 1):5.1f} % n={e.count:7d} {e.key[:110]}\n')
    with open(OUT + '.cpu', 'w') as f:
        for e in sorted(p.key_averages(), key=lambda e: -e.self_cpu_time_total)[:40]:
            f.write(f'{e.self_cpu_time_total / 1e3:10.2f} ms cpu-self n={e.count:7d} {e.key[:100]}\n')
    print('[prof126] wrote', OUT, flush=True)


threading.Thread(target=_prof, daemon=True).start()
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run126.py')
runpy.run_path(sys.argv[0], run_name='__main__')

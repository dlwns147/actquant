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
    if os.environ.get('E126_PROF_TRACE'): p.export_chrome_trace(os.environ['E126_PROF_TRACE'])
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


def _pysample():
    import collections, traceback
    time.sleep(AT + DUR + 15); main = threading.main_thread().ident; inc = collections.Counter(); leaf = collections.Counter(); n = 0
    t_end = time.time() + 20
    while time.time() < t_end:
        fr = sys._current_frames().get(main); n += 1; seen = set()
        if fr is not None:
            leaf[f'{os.path.basename(fr.f_code.co_filename)}:{fr.f_lineno} {fr.f_code.co_name}'] += 1
            while fr is not None:
                k = f'{os.path.basename(fr.f_code.co_filename)}:{fr.f_code.co_name}'
                if k not in seen: inc[k] += 1; seen.add(k)
                fr = fr.f_back
        time.sleep(0.005)
    with open(OUT + '.py', 'w') as f:
        f.write(f'{n} samples (main thread, 5 ms)\n-- inclusive\n')
        for k, v in inc.most_common(45): f.write(f'{100 * v / n:5.1f} % {k}\n')
        f.write('-- leaf line\n')
        for k, v in leaf.most_common(30): f.write(f'{100 * v / n:5.1f} % {k}\n')


if os.environ.get('E126_PROF_PY') == '1': threading.Thread(target=_pysample, daemon=True).start()
threading.Thread(target=_prof, daemon=True).start()
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run126.py')
runpy.run_path(sys.argv[0], run_name='__main__')

"""CPU-only protocol test of utils/awq_pool's file queue (remote helpers on other nodes).

Fake workers speak the exact _worker_main message protocol (ready / bundle / ok) and return a
loss that is a pure function of the arch, so every map() result can be checked exactly:
  1. a master with 1 local worker + a helper process with 2 workers: all results correct,
     some served remotely, max_bundle cuts W groups;
  2. the helper is SIGKILLed mid-round: its claimed bundles are retried and the round still
     returns exact results;
  3. a fresh helper joins again, then close() writes 'closed' and the helper exits by itself.
    python tests/test_awq_pool_queue.py
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import awq_pool  # noqa: E402

SLEEP = 0.4


def fake_worker(gpu_id, wid, task_q, result_q, cfg, recycle_after):
    result_q.put(('ready', wid, None, None))
    while True:
        task = task_q.get()
        if task is None:
            break
        _gid, items = task
        result_q.put(('bundle', wid, None, [i for i, _ in items]))
        for i, arch in items:
            time.sleep(SLEEP)
            result_q.put(('ok', wid, i, (arch['id'] * 1e-3, SLEEP)))


def archs(n, off=0):
    return [dict(q=dict(w=[k % 5]), id=k + off) for k in range(n)]


def main():
    qdir = tempfile.mkdtemp(prefix='poolq_')
    lines = []
    log = lambda s: (lines.append(s), print(s, flush=True))   # noqa: E731
    awq_pool.HB_STALE, awq_pool.OFFER_TTL = 30, 5               # the test cannot wait 10 min for a lost helper (> HB_EVERY)
    pool = awq_pool.AWQEvalPool(['0'], dict(seed=0, worker_log_dir=None), log=log, max_bundle=2,
                                qdir=qdir, worker_fn=fake_worker)
    def watchdog():                                             # a hang -> dump the queue state, fail fast
        time.sleep(240)
        for d in ('tasks', 'claimed', 'results', 'helpers'):
            print(f'[watchdog] {d}: {sorted(os.listdir(os.path.join(qdir, d)))[:20]}', flush=True)
        print(f'[watchdog] offered {sorted(pool._offered)} remote {dict((k, v["left"]) for k, v in pool._remote.items())}', flush=True)
        os._exit(1)
    import threading
    threading.Thread(target=watchdog, daemon=True).start()
    helper = lambda: subprocess.Popen([sys.executable, __file__, '--helper', qdir], start_new_session=True)   # noqa: E731
    h = helper()
    time.sleep(3)
    # 1. normal round
    A = archs(40)
    out = pool.map(A)
    assert out == [a['id'] * 1e-3 for a in A], out
    n_remote = sum(1 for s in lines if 'worker r:' in s)
    assert n_remote > 0, 'no remote result'
    assert any('-> 20 bundles' in s for s in lines), 'max_bundle did not cut the W groups'
    print(f'[test] 1 ok: 40/40 exact, {n_remote} served by the helper', flush=True)
    # 2. helper killed mid-round
    lines.clear()
    A = archs(40, off=100)
    import threading
    threading.Timer(2.5, lambda: os.killpg(h.pid, signal.SIGKILL)).start()   # helper + its workers, like scancel
    t0 = time.time()
    out = pool.map(A)
    assert out == [a['id'] * 1e-3 for a in A], out
    lost = [s for s in lines if 'lost a bundle' in s]
    print(f'[test] 2 ok: exact after SIGKILL ({len(lost)} bundles retried, {time.time() - t0:.0f}s)', flush=True)
    # 3. a new helper joins; close() makes it exit
    for d in ('helpers',):
        for f in os.listdir(os.path.join(qdir, d)):
            os.remove(os.path.join(qdir, d, f))                # the killed helper never removed its heartbeat
    h2 = helper()
    time.sleep(3)
    lines.clear()
    A = archs(30, off=200)
    out = pool.map(A)
    assert out == [a['id'] * 1e-3 for a in A], out
    assert any('worker r:' in s for s in lines), 'second helper not used'
    pool.close()
    h2.wait(timeout=30)
    assert os.path.exists(os.path.join(qdir, 'closed'))
    print(f'[test] 3 ok: second helper served, exited with code {h2.returncode} after close()', flush=True)
    shutil.rmtree(qdir)
    print('[test] ALL OK', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--helper':
        awq_pool.serve_files(sys.argv[2], ['0', '1'], worker_fn=fake_worker,
                             log=lambda s: print('    ' + s, flush=True))
    else:
        main()

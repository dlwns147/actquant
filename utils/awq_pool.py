"""Arch-parallel multi-GPU evaluation pool for expensive weight backends (AWQ).

Why not `accelerate launch --num_processes N` (the existing DP path)? DP shards the
CALIBRATION BATCHES of one arch across ranks — but with --w_method awq every rank
still runs the per-arch run_awq quantization (~7.7 min build, the bottleneck) on its
own copy, so the build is DUPLICATED N times and only the ~1.5 min JSD pass speeds
up. Arch-level parallelism (each worker owns whole archs) gives the full ~N x.

Design (mirrors tests/awq_alloc_flip/pilot.py per-arch loop):
  * N persistent spawn-context workers, each pinned to one GPU via
    CUDA_VISIBLE_DEVICES *before* any CUDA init, each holding its own
    LlamaEvaluator (loaders + dense teacher logits stay resident; only the
    per-arch AWQ model is built/dropped).
  * restart-safe: a worker that dies mid-task (run_awq's known inter-build
    memory leak) is respawned and the task requeued (<=3 tries -> nan);
    workers also self-recycle every `recycle_after` archs as leak defense.
  * map(archs) preserves input order; hard failures return nan (caller drops).
  * KV-REUSE (WAFE): the AWQ build depends ONLY on the W allocation, so map() groups
    archs by their W (arch['q']['w']) and dispatches each group as ONE bundle task.
    A worker builds the weights once per bundle (evaluator.sample) then sweeps the
    bundle's KV variants via evaluator.apply_kv + eval(model=...) — NO rebuild. This
    is what makes --companion_kv cheap: N companions sharing a W-anchor cost 1 build,
    not N. Reduces to per-arch behaviour when every arch has a distinct W.
  * max_bundle (2026-10-02): with awq_table a W build is ~2 s against a ~30 s eval, so
    big W groups only serialise work on one GPU (round tail: one worker finishing 5 archs
    alone). Groups are cut into bundles of <= max_bundle and dispatched longest first.
  * REMOTE GPUs (qdir, 2026-10-02): jobs run in per-node docker containers on the default
    bridge network, so no TCP queue reaches another node -- but the checkout is shared, so
    helpers on other nodes join through a FILE QUEUE in <qdir>: the master's bridge thread
    moves bundles from task_q to <qdir>/tasks/ while some helper reports idle workers, a
    helper claims one by an atomic rename and writes one result file per arch, and the
    bridge feeds those into result_q as if a local worker had sent them (map() unchanged).
    A helper is `python -m utils.awq_pool --join <qdir>`; it builds its workers from the
    master's cfg (sha-checked per task) and exits when the master closes or goes silent.
"""
import glob
import hashlib
import json
import os
import pickle
import socket
import threading
import multiprocessing as mp
from queue import Empty
from time import time

MAX_TRIES = 3
HB_STALE = 600        # s without a helper heartbeat -> its claimed bundles are retried elsewhere
REMOTE_TTL = 1800     # s a claimed remote bundle may run before it is presumed lost
OFFER_TTL = 60        # s an offered bundle may sit unclaimed before the master takes it back
MASTER_GONE = 3600    # s without a master heartbeat -> a helper exits (frees its GPUs)
HB_EVERY = 10         # s between helper heartbeats when its idle count does not change
DEBUG = bool(os.environ.get('AWQ_POOL_DEBUG'))   # log every file-queue transition
QUEUE_ENV = ('ACTQUANT_KV_ROTATE', 'ACTQUANT_KV_ROTATE_BASIS', 'KV_STRIDE_KEEP')   # what workers read at spawn (enable_from_env)


def _atomic_write(path, obj, binary=False):
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'wb' if binary else 'w') as f:
        pickle.dump(obj, f) if binary else json.dump(obj, f)
    os.replace(tmp, path)


def _spec_sha(spec):
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def _worker_main(gpu_id, wid, task_q, result_q, cfg, recycle_after):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)   # before any CUDA init
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # 2026-11-07: 24 GB GPUs ran out of memory on fragmentation after a few configs
    # QUIET WORKERS: redirect this worker's OS-level stdout+stderr (fd 1/2) to a per-worker
    # log file BEFORE any import/CUDA init, so run_awq / tqdm / C-extension prints don't flood
    # the terminal — only the main process's [awq_pool] aggregate lines show. dup2 (not just
    # sys.stdout) is required to catch C-level and tqdm(stderr) output. Progress still reaches
    # main via result_q (unaffected). worker_log_dir=None keeps the old inline spew.
    log_dir = cfg.get('worker_log_dir')
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        # one log per GPU (11-11): recycled workers append to their GPU's file instead of adding worker<N>_gpu<g>.log each time
        _f = open(os.path.join(log_dir, f'gpu{gpu_id}.log'), 'a', buffering=1); _f.write(f'===== worker {wid} (pid {os.getpid()})\n')
        os.dup2(_f.fileno(), 1); os.dup2(_f.fileno(), 2)
    import json
    from model.kv_rotation import enable_from_env
    enable_from_env()      # spawn loses the parent's fake_quant re-binding
    from evaluator import LlamaEvaluator
    from utils.func import init_accelerator, set_seed, process_dtype, clean_up
    if cfg.get('keep_last_prefill'):                     # 2026-11-07: search.py --keep_last_prefill reaches the workers
        import utils.eval as _ue0
        _ue0.KEEP_LAST_PREFILL = True
    set_seed(cfg['seed'])
    config = json.load(open(cfg['config']))[cfg['model_name']]
    accelerator, device_map = init_accelerator('0', config)
    evaluator = LlamaEvaluator(
        config, accelerator=accelerator, device_map=device_map,
        model_id=f"{cfg['model_path']}/{cfg['model_name']}",
        method=cfg['method'], quant_model_paths=cfg['quant_model_paths'],
        outlier=None, seqlen=cfg['seqlen'], min_seqlen=cfg.get('min_seqlen', 0),
        n_sample=cfg['n_sample'],
        datasets=[cfg['dataset']], dtype=process_dtype(cfg['dtype']),
        bits=cfg['bits'], group_size=cfg['group_size'],
        residual_length=cfg['residual_length'], attn_sink=cfg['attn_sink'],
        k_quant_scheme=cfg['k_quant_scheme'], v_quant_scheme=cfg['v_quant_scheme'],
        loss_func=cfg['loss_func'], last_tokens=cfg['last_tokens'],
        awq_table=cfg.get('awq_table'),   # 2026-09-29: awq_table backend (tests/elite_search.py --workers)
        doc_ids=cfg.get('doc_ids'),        # 2026-10-13: a search objective on chosen documents (protocol 'doc_ids')
        route_fisher=cfg.get('route_fisher'), route_content=cfg.get('route_content', False), route_copysel=cfg.get('route_copysel', ''))   # 2026-11-09: Fisher-weighted routing divergence as the value (utils/route_metric.py)
    cpfv = None
    if cfg.get('value') == 'cpf':                       # 2026-11-30: code position fidelity as the search value (utils/cpf_metric.py, PROJECT.md 11-30)
        from utils.cpf_metric import CPFValue
        from utils.data import get_tokenizer
        cpfv = CPFValue(get_tokenizer(f"{cfg['model_path']}/{cfg['model_name']}", use_fast=True), cfg['model_name'])
    result_q.put(('ready', wid, None, None))
    n_builds = 0
    while True:
        task = task_q.get()
        if task is None:
            break
        # task = (gid, [(i, arch), ...]) — all archs share ONE W-allocation, so we build
        # the weights ONCE (first arch, via sample) then swap KV for the rest (apply_kv +
        # eval(model=)) with no rebuild. A build failure aborts the whole bundle.
        gid, items = task
        # announce the WHOLE bundle up front so a mid-bundle death requeues every
        # not-yet-finished arch (not just the one in flight)
        result_q.put(('bundle', wid, None, [i for i, _ in items]))
        built = False
        try:
            import utils.eval as _ue
            if cpfv is not None and cpfv.T is None:     # teacher once per worker (rebuilds the model; the bundle's first arch rebuilds again)
                a0_ = items[0][1]; a0_ = {k: v for k, v in a0_.items() if k != '_docs'} if isinstance(a0_, dict) else a0_
                cpfv.teacher(evaluator, accelerator, a0_, cfg)
            for pos, (i, arch) in enumerate(items):
                t0 = time()
                docs = arch.get('_docs') if isinstance(arch, dict) else None      # 2026-10-13: document subset
                if docs is not None:
                    arch = {k: v for k, v in arch.items() if k != '_docs'}
                _ue.DOC_SUBSET = set(int(d) for d in docs) if docs is not None else None
                _ue.PER_SEQ = [] if docs is not None else None        # per-document values come back with the mean
                try:
                    if not built:
                        evaluator.sample(arch)          # W build + this arch's KV
                        built = True
                    else:
                        evaluator.apply_kv(arch)        # cheap KV swap, weights reused
                    m, _ = evaluator.eval(accelerator=accelerator, arch=arch, metric='loss',
                                          model=evaluator.model, loss_func=cfg['loss_func'],
                                          stride=cfg['stride'], prefill_prompt=cfg['prefill_prompt'],
                                          score=cfg.get('score', 'last'))
                    pd_ = [float(v) for v in _ue.PER_SEQ] if _ue.PER_SEQ is not None else None
                    val_ = cpfv.value(evaluator.model) if cpfv is not None else float(list(m.values())[0])
                    result_q.put(('ok', wid, i, (val_, round(time() - t0, 1), pd_)))
                    _ue.DOC_SUBSET = None; _ue.PER_SEQ = None
                except Exception as e:                  # noqa: BLE001 — report, main decides
                    _ue.DOC_SUBSET = None; _ue.PER_SEQ = None
                    result_q.put(('err', wid, i, repr(e)[:500]))
                    if not built:                       # build (first arch) failed -> whole bundle can't run
                        for (i2, _a2) in items[pos + 1:]:
                            result_q.put(('err', wid, i2, 'bundle build failed'))
                        break
        finally:
            # awq_table: evaluator.model IS the FP master that every sample() restores in place
            # (AWQTableModel) -- dropping it made every later bundle fail ('NoneType'.config)
            if evaluator.model is not None and getattr(evaluator, 'awq_tm', None) is None:
                del evaluator.model
                evaluator.model = None
            clean_up()
        n_builds += 1                                   # recycle counts BUILDS (the leak source), not evals
        if recycle_after and n_builds >= recycle_after:
            result_q.put(('recycle', wid, None, None))
            return


class AWQEvalPool:
    def __init__(self, gpu_ids, cfg, recycle_after=32, log=print, max_bundle=0, qdir=None, worker_fn=None):
        self.cfg, self.recycle_after, self.log = cfg, recycle_after, log
        self.max_bundle, self.worker_fn, self.qdir = max_bundle, worker_fn or _worker_main, qdir
        self.ctx = mp.get_context('spawn')
        self.task_q, self.result_q = self.ctx.Queue(), self.ctx.Queue()
        self.procs = {}        # wid -> (process, gpu_id)
        self.claims = {}       # wid -> task index currently being evaluated
        self._next_wid = 0
        self._gid = 0
        for g in gpu_ids:
            self._spawn(g)
        self.log(f"[awq_pool] spawning {len(self.procs)} workers on GPUs {list(gpu_ids)} "
                 f"(each loads model + dense teacher logits once)")
        if qdir:
            self._open_file_queue(qdir)

    def _spawn(self, gpu):
        wid = self._next_wid; self._next_wid += 1
        p = self.ctx.Process(target=self.worker_fn, daemon=True,
                             args=(gpu, wid, self.task_q, self.result_q, self.cfg, self.recycle_after))
        p.start()
        self.procs[wid] = (p, gpu)

    # ---- remote GPUs: the master side of the file queue ----
    def _open_file_queue(self, qdir):
        for s in ('tasks', 'claimed', 'results', 'helpers'):
            os.makedirs(os.path.join(qdir, s), exist_ok=True)
        for s in ('tasks', 'claimed', 'results'):               # a previous master's leftovers are void
            for f in os.listdir(os.path.join(qdir, s)):
                try:
                    os.remove(os.path.join(qdir, s, f))
                except FileNotFoundError:
                    pass
        if os.path.exists(os.path.join(qdir, 'closed')):
            os.remove(os.path.join(qdir, 'closed'))
        spec = dict(cfg=self.cfg, env={k: os.environ[k] for k in QUEUE_ENV if k in os.environ})
        self._spec_sha = _spec_sha(spec)
        _atomic_write(os.path.join(qdir, 'spec.json'), spec)
        _atomic_write(os.path.join(qdir, 'master.json'), dict(t=time(), sha=self._spec_sha))
        self._offered, self._remote, self._nfid = {}, {}, 0
        self._stop = threading.Event()
        self._bridge = threading.Thread(target=self._bridge_loop, daemon=True)
        self._bridge.start()
        self.log(f"[awq_pool] file queue {qdir} open: GPUs on other nodes join with "
                 f"`python -m utils.awq_pool --join {qdir}`")

    def _bridge_loop(self):
        while not self._stop.wait(2):
            try:
                self._bridge_step()
            except Exception as e:                              # noqa: BLE001 — the bridge must not die silently
                self.log(f"[awq_pool] bridge: {e!r}")

    def _bridge_step(self):
        q, now = self.qdir, time()
        _atomic_write(os.path.join(q, 'master.json'), dict(t=now, sha=self._spec_sha))
        helpers = {}
        for f in glob.glob(os.path.join(q, 'helpers', '*.json')):
            try:
                h = json.load(open(f))
            except (ValueError, OSError):
                continue
            if now - h['t'] < HB_STALE and h.get('sha') == self._spec_sha:
                helpers[h['hid']] = h
        # claims: offered -> running remotely
        for f in glob.glob(os.path.join(q, 'claimed', '*.pkl')):
            hid, fid = os.path.basename(f)[:-4].split('__')
            try:
                os.remove(f)
            except OSError:
                pass
            rec = self._offered.pop(fid, None)
            if rec is not None:
                self._remote[fid] = dict(left={i for i, _ in rec['items']}, hid=hid, t=now)
            if DEBUG:
                self.log(f"[awq_pool] bridge: claim {fid} by {hid} ({'ok' if rec is not None else 'NOT OFFERED'})")
        # results -> result_q, exactly as a local worker would have sent them
        for f in glob.glob(os.path.join(q, 'results', '*.json')):
            try:
                r = json.load(open(f))
            except (ValueError, OSError):
                continue
            if r['fid'] in self._offered:                       # claimed+finished before the claim was seen: next step
                continue
            try:
                os.remove(f)
            except OSError:
                pass
            rec = self._remote.get(r['fid'])
            if rec is None or r['i'] not in rec['left']:        # stale: a lost bundle already retried elsewhere
                if DEBUG:
                    self.log(f"[awq_pool] bridge: result {r['fid']}/{r['i']} discarded as stale")
                continue
            rec['left'].discard(r['i'])
            self.result_q.put((r['kind'], f"r:{rec['hid']}", r['i'], r['payload']))
            if not rec['left']:
                del self._remote[r['fid']]
        # lost helpers (no heartbeat) or a bundle that never finished -> 'err' = map() retries it
        for fid, rec in list(self._remote.items()):
            if (rec['hid'] not in helpers and now - rec['t'] > HB_STALE) or now - rec['t'] > REMOTE_TTL:
                del self._remote[fid]
                self.log(f"[awq_pool] helper {rec['hid']} lost a bundle of {len(rec['left'])} -> retried")
                for i in rec['left']:
                    self.result_q.put(('err', f"r:{rec['hid']}", i, 'remote bundle lost'))
        # take back offers nobody claimed (the rename races a helper's claim: whoever renames first owns it)
        for fid, rec in list(self._offered.items()):
            if now - rec['t'] > OFFER_TTL:
                src = os.path.join(q, 'tasks', f'{fid}.pkl')
                try:
                    os.rename(src, src + '.back')
                except FileNotFoundError:
                    if now - rec['t'] > REMOTE_TTL:             # claimed but the claim never surfaced: run it here
                        del self._offered[fid]
                        self.log(f"[awq_pool] offer {fid} claimed but never reported -> requeued")
                        self.task_q.put((rec['gid'], rec['items']))
                    continue                                    # claimed meanwhile -> seen next step
                os.remove(src + '.back')
                del self._offered[fid]
                if DEBUG:
                    self.log(f"[awq_pool] bridge: took back {fid}")
                self.task_q.put((rec['gid'], rec['items']))
        # offer one bundle per idle remote worker
        idle = sum(h['idle'] for h in helpers.values())
        while idle > len(self._offered):
            try:
                task = self.task_q.get_nowait()
            except Empty:
                break
            gid, items = task
            self._nfid += 1
            fid = f'{os.getpid()}-{self._nfid:07d}'
            _atomic_write(os.path.join(q, 'tasks', f'{fid}.pkl'),
                          dict(fid=fid, items=items, sha=self._spec_sha), binary=True)
            self._offered[fid] = dict(gid=gid, items=items, t=now)
            if DEBUG:
                self.log(f"[awq_pool] bridge: offered {fid} ({len(items)} archs, {idle} idle remote)")

    def _put_bundle(self, idxs, archs):
        """Enqueue archs[idxs] as one bundle task (they must share a W-allocation for the
        weight build to be reused across them)."""
        self._gid += 1
        self.task_q.put((self._gid, [(i, archs[i]) for i in idxs]))

    def _fail_or_retry(self, i, archs, tries, out):
        """Returns 1 if the task terminally failed (pending decreases), else 0. A retry
        re-enqueues the arch as a SINGLETON bundle (its W group is abandoned — rebuilds)."""
        tries[i] += 1
        if tries[i] >= MAX_TRIES:
            out[i] = float('nan')
            self.log(f"[awq_pool] task {i} failed {tries[i]}x -> nan (dropped)")
            return 1
        self._put_bundle([i], archs)
        return 0

    def map(self, archs):
        """Evaluate archs on the pool; returns losses in input order (nan = failed).
        Archs are grouped by W-allocation and each group is one bundle task, so a single
        AWQ build serves every KV variant sharing that W (companion/WAFE reuse)."""
        n = len(archs)
        out = [None] * n
        tries = [0] * n
        self.perdoc = [None] * n; self.secs = [None] * n            # per-document values / seconds of the last map()
        self._gid = 0
        # group by W-allocation (arch['q']['w']); each group -> one build, KV-swept
        groups = {}
        for i, a in enumerate(archs):
            groups.setdefault(json.dumps(a['q']['w'], sort_keys=True), []).append(i)
        bundles = []
        for idxs in groups.values():
            step = self.max_bundle or len(idxs)
            bundles += [idxs[k:k + step] for k in range(0, len(idxs), step)]
        for idxs in sorted(bundles, key=len, reverse=True):    # longest first -> a short round tail
            self._put_bundle(idxs, archs)
        self.log(f"[awq_pool] {n} archs -> {len(groups)} W-build groups -> {len(bundles)} bundles "
                 f"({n - len(bundles)} rebuilds saved by KV-reuse)")
        pending, t0, t_sweep, t_last = n, time(), time(), time()
        while pending > 0:
            try:
                kind, wid, i, payload = self.result_q.get(timeout=30)
            except Empty:
                kind = None
            if kind is None or time() - t_sweep > 60:          # results may flow from remote helpers -> sweep on a clock too
                t_sweep = time()
                pending -= self._sweep(archs, tries, out)
                if self.qdir and time() - t_last > 600 and int(time() - t_last) % 600 < 60:   # a stall: show where the archs are
                    self.log(f"[awq_pool] no result for {(time() - t_last) / 60:.0f} min: {pending} pending, "
                             f"{len(self._offered)} offered, {len(self._remote)} on helpers, {len(self.procs)} local workers")
                if kind is None:
                    continue
            if kind == 'ready':
                self.log(f"[awq_pool] worker {wid} ready")
            elif kind == 'bundle':
                self.claims[wid] = set(payload)   # every arch index this worker now owns
            elif kind == 'ok':
                self.claims.get(wid, set()).discard(i)
                if out[i] is not None:                          # a late duplicate of a retried arch
                    continue
                y, sec = payload[0], payload[1]
                self.perdoc[i] = payload[2] if len(payload) > 2 else None; self.secs[i] = sec
                out[i] = y; pending -= 1; t_last = time()
                self.log(f"[awq_pool] {n - pending}/{n} loss={y:.4f} ({sec:.0f}s, worker {wid}, "
                         f"elapsed {(time() - t0) / 60:.0f}m)")
            elif kind == 'err':
                self.claims.get(wid, set()).discard(i)
                if out[i] is not None:
                    continue
                self.log(f"[awq_pool] task {i} error (try {tries[i] + 1}): {payload}")
                pending -= self._fail_or_retry(i, archs, tries, out)
            elif kind == 'recycle':
                if wid not in self.procs:       # 2026-10-12: the liveness sweep already saw it exit and respawned it
                    continue
                p, g = self.procs.pop(wid)
                p.join(timeout=60)
                self._spawn(g)
        return out

    def _sweep(self, archs, tries, out):
        """Liveness sweep: requeue ALL outstanding archs of dead local workers' bundles and respawn
        them. Returns the number of archs that thereby failed terminally."""
        failed = 0
        for wid, (p, g) in list(self.procs.items()):
            if not p.is_alive():
                del self.procs[wid]
                outstanding = [j for j in self.claims.pop(wid, set()) if out[j] is None]
                self.log(f"[awq_pool] worker {wid} (gpu {g}) died"
                         + (f" on {len(outstanding)} outstanding archs" if outstanding else "")
                         + " -> respawn")
                for j in outstanding:
                    failed += self._fail_or_retry(j, archs, tries, out)
                self._spawn(g)
        return failed

    def close(self):
        if self.qdir:
            self._stop.set()
            self._bridge.join(timeout=30)
            open(os.path.join(self.qdir, 'closed'), 'w').close()   # helpers exit
        for _ in self.procs:
            self.task_q.put(None)
        for p, _ in self.procs.values():
            p.join(timeout=120)
        self.log("[awq_pool] closed")


def serve_files(qdir, gpu_ids, worker_fn=None, log=print):
    """A helper on another node: run local workers for the master that owns <qdir> (see the
    module doc). Claims at most one bundle per idle worker, reports every arch as its own
    result file, and turns its own dead workers' archs into 'err' results (the master retries).
    A helper may be submitted before its master starts: it waits (up to MASTER_GONE) for a live master."""
    # The master's liveness is read from master.json's mtime (stat), never by opening it: helpers
    # re-opening it every second blocked the master's os.replace() of it on the shared file system
    # until the helpers exited (union stage 2, 10-26: master silent ~1 h -> every helper left).
    mf, sf = os.path.join(qdir, 'master.json'), os.path.join(qdir, 'spec.json')
    t_wait = time()
    while True:                                                 # a live master = fresh heartbeat + its spec on disk
        try:
            if time() - os.stat(mf).st_mtime < 300 and os.path.exists(sf) \
                    and not os.path.exists(os.path.join(qdir, 'closed')):
                break
        except OSError:
            pass
        if time() - t_wait > MASTER_GONE:
            log(f"[awq_pool] no live master at {qdir} after {MASTER_GONE / 60:.0f} min -> exit")
            return
        threading.Event().wait(15)
    spec_mt = os.stat(sf).st_mtime_ns
    spec = json.load(open(sf))
    sha = _spec_sha(spec)
    os.environ.update(spec['env'])                              # spawned workers re-read these (enable_from_env)
    hid = f"{os.environ.get('SLURM_JOB_ID', os.getpid())}-{socket.gethostname()}"
    cfg = dict(spec['cfg'])
    if cfg.get('worker_log_dir'):
        cfg['worker_log_dir'] = os.path.join(cfg['worker_log_dir'], f'helper-{hid}')
    pool = AWQEvalPool(gpu_ids, cfg, recycle_after=64, log=log, worker_fn=worker_fn)
    hbf = os.path.join(qdir, 'helpers', f'{hid}.json')
    ready, inflight, owner = set(), {}, {}                      # inflight: fid -> local idxs left; owner: local idx -> (fid, i)
    nloc, n_done, t_hb, t_sweep, last_idle = 0, 0, 0.0, time(), -1

    def emit(kind, li, payload):
        fid, i = owner.pop(li)
        inflight[fid].discard(li)
        if not inflight[fid]:
            del inflight[fid]
        _atomic_write(os.path.join(qdir, 'results', f'{fid}__{i}.json'),
                      dict(fid=fid, i=i, kind=kind, payload=payload))

    log(f"[awq_pool] helper {hid} joined {qdir} (spec {sha})")
    try:
        while True:
            now = time()
            try:
                t_m = os.stat(mf).st_mtime
            except OSError:
                t_m = now
            if os.path.exists(os.path.join(qdir, 'closed')) or now - t_m > MASTER_GONE:
                log(f"[awq_pool] helper {hid}: master closed or silent -> exit ({n_done} archs done)")
                break
            sha_now = sha
            try:                                                # a restarted master rewrites spec.json
                mt = os.stat(sf).st_mtime_ns
                if mt != spec_mt:
                    sha_now, spec_mt = _spec_sha(json.load(open(sf))), mt
            except (ValueError, OSError):
                pass
            if sha_now != sha:
                log(f"[awq_pool] helper {hid}: the master's spec changed ({sha_now} != {sha}) -> exit")
                break
            idle = max(0, len(ready) - len(inflight))
            if idle != last_idle or now - t_hb > HB_EVERY:
                _atomic_write(hbf, dict(hid=hid, idle=idle, t=now, sha=sha))
                t_hb, last_idle = now, idle
            if idle > 0:                                        # claim: read first, then the atomic rename decides
                for f in sorted(glob.glob(os.path.join(qdir, 'tasks', '*.pkl')))[:idle]:
                    try:
                        t = pickle.load(open(f, 'rb'))
                        os.rename(f, os.path.join(qdir, 'claimed', f"{hid}__{t['fid']}.pkl"))
                    except (OSError, EOFError, pickle.UnpicklingError):
                        continue                                # another helper / the master took it
                    if t['sha'] != sha:
                        raise SystemExit(f"[awq_pool] helper {hid}: task spec {t['sha']} != {sha}")
                    items = []
                    for i, a in t['items']:
                        nloc += 1
                        owner[nloc] = (t['fid'], i)
                        items.append((nloc, a))
                    inflight[t['fid']] = {li for li, _ in items}
                    pool._gid += 1
                    pool.task_q.put((pool._gid, items))
                    if DEBUG:
                        log(f"[awq_pool] helper {hid}: claimed {t['fid']} ({len(items)} archs)")
            try:
                kind, wid, li, payload = pool.result_q.get(timeout=1)
            except Empty:
                kind = None
            if kind == 'ready':
                ready.add(wid)
                log(f"[awq_pool] helper {hid}: worker {wid} ready")
            elif kind == 'bundle':
                pool.claims[wid] = set(payload)
            elif kind in ('ok', 'err'):
                pool.claims.get(wid, set()).discard(li)
                if li in owner:
                    n_done += kind == 'ok'
                    if DEBUG:
                        log(f"[awq_pool] helper {hid}: {kind} {owner[li]}")
                    emit(kind, li, payload)
            elif kind == 'recycle':
                ready.discard(wid)
                if wid in pool.procs:           # the liveness sweep may already have seen it exit and respawned it (as in the master)
                    p, g = pool.procs.pop(wid)
                    p.join(timeout=60)
                    pool._spawn(g)
            if time() - t_sweep > 30:
                t_sweep = time()
                for wid, (p, g) in list(pool.procs.items()):
                    if not p.is_alive():
                        del pool.procs[wid]
                        ready.discard(wid)
                        for li in pool.claims.pop(wid, set()):
                            if li in owner:
                                emit('err', li, 'helper worker died')
                        log(f"[awq_pool] helper {hid}: worker {wid} (gpu {g}) died -> respawn")
                        pool._spawn(g)
    finally:
        for li in list(owner):                                  # hand back what is unfinished -> the master retries now
            emit('err', li, 'helper exiting')
        try:
            os.remove(hbf)
        except OSError:
            pass
        for wid in list(pool.procs):
            pool.task_q.put(None)
        for p, _ in pool.procs.values():
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='join a running AWQEvalPool master from another node (file queue)')
    ap.add_argument('--join', required=True, help="the master's queue dir (elite_search: <out>/pool_q)")
    ap.add_argument('--gpus', type=int, default=0, help='workers on this node; 0 = every visible GPU')
    a_ = ap.parse_args()
    import torch
    serve_files(a_.join, [str(g) for g in range(a_.gpus or torch.cuda.device_count())])

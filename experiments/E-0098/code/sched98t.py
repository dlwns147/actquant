"""E-0098 exec_16 scheduler for engine98t: one process holds the whole item pool; ONE slice of MF rows (MF up to 512, Tmax = the run's
cap + prompt), immediate refill of every freed row from the pool (continuous batching), row tiers + in-slice compaction once the pool
is empty (engine98i), optional wall-clock window (bench: stop after W seconds, count the tokens generated inside it).
Per-step host work: one token vector, one done vector, one sampler transfer (engine98t host path); prefill of a joining item is the
existing one-item prefill (not chunked / batched yet: see report).
run(eng, items, B, Tmax, choose, on_done, log, window) -> dict(calls, wall, tok, tok_in_window, rows_hist, ...)."""
import time
import torch
import engine98f as EF


def run(s, items, B, Tmax, choose_batch, on_done=None, log=None, window=0.0, log_every=30.0):
    MF = EF.MF; assert B <= MF, (B, MF)
    sl = s.slice_cls(s, Tmax); q = list(items); nxt = {}; t0 = time.time(); steps = 0; ntok = 0; npre = 0; tpre = 0.0
    hist = {}; lastlog = t0; lasttok = 0; trace = []

    def admit(r):
        nonlocal ntok, npre, tpre
        it = q.pop(0); ta = time.time(); c1, lg = s.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
        it['_gen'] = []; sl.items[r] = it; sl.set_meta(r)
        tok = choose_batch(lg.view(1, -1), [(it, 0)])[0]; tpre += time.time() - ta; npre += 1
        it['_gen'].append(tok); nxt[r] = tok; ntok += 1
        if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(r)

    def fin(r):
        it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); nxt.pop(r, None); sl.set_meta(r)
        if on_done: on_done(it)

    for r in range(B):
        if q: admit(r)
    stopped = False
    while any(it is not None for it in sl.items):
        if window and time.time() - t0 >= window: stopped = True; break
        live = [r for r in range(MF) if sl.items[r] is not None]
        if s.tier_ok and not q:
            m = s.tier_of(len(live)); hi = [r for r in live if r >= m]
            if hi:
                free = [r for r in range(m) if sl.items[r] is None]
                for r, r2 in zip(hi, free):
                    tok = nxt.pop(r); s._move(sl, r, sl, r2); nxt[r2] = tok
                live = [r for r in range(MF) if sl.items[r] is not None]
        m = s.tier_of(max(live) + 1)
        toks = torch.full((m,), s.pad_id, dtype=torch.long)
        toks[live] = torch.tensor([nxt[r] for r in live], dtype=torch.long)
        lg = s.step(sl, toks, m); steps += 1; hist[len(live)] = hist.get(len(live), 0) + 1
        tk = choose_batch(lg, [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(m)])
        for r in live:
            it = sl.items[r]; tok = tk[r]
            it['_gen'].append(tok); nxt[r] = tok; ntok += 1
            if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(r)
        for r in range(B):
            if sl.items[r] is None and q: admit(r)
        now = time.time()
        if now - lastlog >= log_every:
            rate = (ntok - lasttok) / (now - lastlog); trace.append((round(now - t0, 1), len(live), round(rate)))
            if log: log(f'[e98t] {now - t0:.0f}s calls {steps} live {len(live)} pool {len(q)} tok {ntok} rate {rate:.0f} tok/s prefill {npre} ({tpre:.0f}s) tiers {s.tstats}')
            lastlog, lasttok = now, ntok
    wall = time.time() - t0
    s._cur_slice = None
    if s.state_store is not None: s.state_store.cur = None
    return dict(calls=steps, wall=wall, tok=ntok, tok_per_s=ntok / wall, stopped_by_window=stopped, prefill_n=npre, prefill_s=tpre,
                moves=s.stats['moves'], tiers=dict(s.tstats), live_hist=hist, trace=trace,
                unfinished=sum(1 for it in sl.items if it is not None), pool_left=len(q))

"""E-0099 exec_2 probe, one (model, arm) per process: (1) largest B that fits, long-input (Tmax_li) and long-output (Tmax_lo) buffers, with full-batch step time;
(2) 8 greedy items at B 8 with a short vs full buffer (Tmax dependence; the full-buffer rows also compare GPU types); (3) long-input and HELMET blocks (16 items each, greedy) at max B.
  python -u thr299.py --model dense|hybrid --arm fp|kv4|kv3|kv2 --tag a100|h200|rtx [--blocks li,he_rag,...] [--smoke]  (cwd = search_tf5)"""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import tasks99 as T
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--arm', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--blocks', default='li,he_rag,he_rricl,he_qa'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--B', type=int, default=0); ap.add_argument('--diag', action='store_true'); ap.add_argument('--TL', type=int, default=0); a = ap.parse_args()
E = f'{T.X}/E-0099'; OUT = f'{E}/results/{"smoke/x2" if a.smoke else "probes/thr2"}'; os.makedirs(OUT, exist_ok=True); name = f'{a.model}_{a.arm}_{a.tag}'
ITEMS = f'/SSD/actquant_rloop/E-0099/items/{a.model}'
TL = a.TL or (40960 if a.model == 'dense' else 65536); TO = 34816   # long-input / long-output buffer, one value for every arm
BLOCKS = dict(li=dict(lbv2=4, ru_mk3=3, ru_vt=3, ru_cwe=3, ru_qa2=3), he_rag=dict(he_nq=4, he_triviaqa=4, he_hotpotqa=4, he_popqa=4),
              he_rricl=dict(he_msmarco=6, he_trec_coarse=2, he_trec_fine=2, he_banking77=2, he_clinic150=2, he_nlu=2), he_qa=dict(he_narrativeqa=6, he_infbench_qa=5, he_infbench_mc=5))
def pool(t):
    if not os.path.exists(f'{ITEMS}/{t}.json'): print('MISSING items', t, flush=True); return []
    el = json.load(open(f'{ITEMS}/{t}.json')); j = [x for x in el if x.get('split') == 'judge']
    return [dict(x, task=t) for x in (j or el)]
from transformers import AutoTokenizer
t00 = time.time()
if a.model == 'dense':
    import engine85 as E85, engine93x as XX, engine93sp as SP, engine93sw as SW, kvlayout as KL, k93w4 as W
    tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
    ev, cfg = E85.build_ev(); L = 36; bits = dict(fp=16, kv4=4, kv3=3, kv2=2)[a.arm]
    arch = dict(q=dict(w={l: [16 if a.arm == 'fp' else 4] * L for l in cfg['linear']}, k=[[bits, 128]] * L, v=[[bits, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
    if a.arm == 'fp':
        model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache(); eng = XX.Engine(model, mode='fp')
    else:
        with W.capture() as cap: model = ev.sample(arch)
        ev.awq_tm.master = None; ev.awq_tm = None; W.attach(model, cap.rec, keep_fake=False); del cap; torch.cuda.empty_cache()
        SP.set_arch_kv(model, None); eng = SW.Engine(model)
        # memory only: engine93s.alloc keeps s.Pl referencing the 128-wide buffers while engine93sp3.alloc builds their replacements (twice the KV memory at alloc);
        # engine93sp3 rebuilds s.Pl itself at its end, so drop the stale references here (no shared file edited, no kernel or data change)
        import engine93s as S93
        _al = S93.Engine.alloc
        def _alloc(self, B, Tmax): _al(self, B, Tmax); self.Pl = None
        S93.Engine.alloc = _alloc
    stops = (151645, 151643)
else:
    import engine97 as E97, arms68 as R, mathscore as M, hyb93b as H
    model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'; fp = a.arm == 'fp'
    ws = R.set_weights(model, 'bf16' if fp else 'awqgptq4')
    if not fp:
        import engine93hq as Q
        sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); sw.check(); sw.drop_fake()
    del ws
    for q in model.parameters(): q.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache(); rt = R.ArmRuntime(model, 'a0', None); att = H.Engine(model).att
    stops = (tok.eos_token_id,)
gc.collect(); torch.cuda.empty_cache()
TOTAL = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
info = dict(model=a.model, arm=a.arm, tag=a.tag, attn=model.config._attn_implementation, load_s=time.time() - t00, model_gib=torch.cuda.memory_allocated() / 2 ** 30, total_gib=TOTAL, gpu=torch.cuda.get_device_name(0))
print(name, info, flush=True)
NL = tuple(i for i in range(len(tok)) if '\n' in tok.decode([i])) + stops   # HELMET stop_new_line: any token containing a newline ends the output
def enc(x): return tok(x['prompt'] if 'prompt' in x else T.template(tok, x), add_special_tokens=False).input_ids
def log(d):
    with open(f'{OUT}/{name}.blocks.jsonl', 'a') as f: f.write(json.dumps(dict(info, **d), default=str) + '\n')
    print('REC', json.dumps(d, default=str), flush=True)


def run(items, B, Tmax, cap_max, st, rec=None):
    """greedy. items: dict(ids, cap, idx, ref). -> median seconds between decode steps with all B slots active (None if never)."""
    ts = []
    if a.model == 'dense':
        eng.alloc(B, Tmax)
        def hook(act, lg, prefill):
            if not prefill: ts.append((time.time(), len(act)))
        eng.on_step = hook
        def done(it, r):
            if rec: rec(it['ref'], r['gen_ids'], r['margins'], r['lps'], r['ents'], r['sec_prefill'], r['sec_decode'])
        eng.run(items, cap_max, greedy=True, seed=99099, on_done=done, stops=st, log=lambda m: None)
        eng.free(); eng.on_step = None
        d = [t1 - t0 for (t0, n0), (t1, n1) in zip(ts, ts[1:]) if n0 == B and n1 == B]
    else:
        for i in items: i.update(stops=st, key=i['idx'], marg=[], ent=[], lp=[], t=[], gen=None)
        def choose(lg, it, n):
            s = lg.float().reshape(1, -1); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
            it['ent'].append(round(float(-(lp.exp() * lp).sum()), 3)); it['marg'].append(round(float(tv[0, 0] - tv[0, 1]), 2))
            j = int(s.argmax()); it['lp'].append(round(float(lp[0, j]), 3)); it['t'].append(time.time()); return j
        fp = a.arm == 'fp'
        eng_ = H.Engine(model, kvb=None, pace_on=False) if fp else E97.EnginePKQ97(model, kvb={i: (2, 2) for i in att}, pace_on=False, graph=False, pace=None) if a.arm == 'kv2' else Q.EnginePKQ(model, kvb={i: dict(kv4=4, kv3=3)[a.arm] for i in att}, pace_on=False, graph=False, pace=None)
        if fp: eng_.pad_id = M.EOT
        start = time.time()
        def done(it):
            if rec: rec(it['ref'], it['_gen'], it['marg'], it['lp'], it['ent'], (it['t'][0] - start) / B, time.time() - it['t'][0])
        try:
            with torch.no_grad(), rt.context(): eng_.run(items, B, Tmax, choose, on_done=done, log=lambda m: None)
        finally:
            del eng_
        # steps of the last item admitted: all B slots are active from its first token until the first item finishes
        last = max(items[:B], key=lambda i: i['t'][0])['t']; end = min(i['t'][-1] for i in items[:B])
        d = [t1 - t0 for t0, t1 in zip(last, last[1:]) if t1 <= end]
    gc.collect(); torch.cuda.empty_cache()
    return sorted(d)[len(d) // 2] if d else None


def attempt(B, Tmax, src, cap):
    items = [dict(ids=src[i % len(src)][1], cap=cap, idx=i, ref=src[i % len(src)][0]) for i in range(B)]
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); oom = False; step = None
    try:
        step = run(items, B, Tmax, cap, ())
    except torch.OutOfMemoryError as e:
        oom = str(e)[:160]
        if a.diag:
            import traceback; traceback.print_exc()
        e = None
    if a.model == 'dense' and oom: eng.free()
    gc.collect(); torch.cuda.empty_cache()
    return oom, dict(B=B, Tmax=Tmax, sec=time.time() - t0, s_step=step, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, oom=oom)


def maxB(Tmax, big, small, kind, tcap):
    """largest B that holds B slots and prefills the longest prompt (search items: the longest prompt first and last, short prompts between, 8 new tokens),
    then one timed run at that B (items = `big`, tcap new tokens). Packed dense buffers come in 32-row slices, so only multiples of 32 are tried there."""
    def trial(B):
        src = [big[0]] + [small[i % len(small)] for i in range(B - 2)] + ([big[0]] if B > 1 else [])
        oom, r = attempt(B, Tmax, src, 8); log(dict(kind=f'try_{kind}', **r)); return (not oom), r['peak_gib']
    if a.model == 'dense' and a.arm != 'fp':
        best = 0
        for B in (32, 64, 96, 128):
            if not trial(B)[0]: break
            best = B
        if not best: return 0, None
    else:
        ok, p1 = trial(1); assert ok, 'OOM at B 1'
        best, pb, fail = 1, p1, 129; nxt = 4
        while True:
            ok, p = trial(nxt)
            if ok: best, pb = nxt, p
            else: fail = nxt
            if best == 128 or fail - best <= max(1, best // 16): break
            slot = (pb - p1) / (best - 1) if best > 1 else 0
            guess = best + int((TOTAL - 1.0 - pb) / slot) if slot > 0.01 else 128
            nxt = guess if best < guess < fail and fail == 129 else (best + fail) // 2
            nxt = min(max(nxt, best + 1), 128, fail - 1)
    while True:
        oom, r = attempt(best, Tmax, big, tcap)
        if not oom: return best, r
        best -= 32 if a.model == 'dense' and a.arm != 'fp' else max(1, best // 16); assert best > 0


long_src = [] if a.B else sorted([(x, enc(x)) for x in pool('lbv2') + pool('ru_cwe')[:20]], key=lambda p: -len(p[1]))
long_src = [p for p in long_src if len(p[1]) <= TL - 1024]
math_src = [(x, enc(x)) for x in pool('math')[-64:]]
if a.diag:
    x0, ids0 = long_src[0]
    for n in (8192, 16384, 24576, 32768, 36864, len(ids0)):
        oom, r = attempt(1, TL, [(x0, ids0[:n])], 4); log(dict(kind='diag', n_in=n, **r))
        if oom: break
    sys.exit(0)
if a.B:
    BL = a.B
elif a.smoke:
    oom, r = attempt(2, TL, long_src, 8); log(dict(kind='smoke_li', **r)); assert not oom
    BL = BO = 2
else:
    BL, r = maxB(TL, long_src[:8], math_src, 'li', 48)
    if not BL:
        log(dict(kind='li_infeasible', Tmax=TL, note='32 rows + prefill of the longest prompt do not fit; fallback Tmax 33280, longer lbv2 items left out'))
        TL = 33280; long_src = [p for p in long_src if len(p[1]) <= TL - 1024]
        BL, r = maxB(TL, long_src[:8], math_src, 'li', 48); assert BL, 'no fit at 33280'
    log(dict(kind='max_li', **r))
    BO, r = maxB(TO, math_src, math_src, 'lo', 200); log(dict(kind='max_lo', **r))
    if BO != 16:
        oom, r16 = attempt(min(16, BO), TO, math_src, 200); log(dict(kind='ref_lo', **r16))
# --- Tmax dependence / GPU-type reference
chk = {}
for lab, tm in (() if a.B else (('short', 4096), ('full', TO))):
    got = {}
    def rec(x, g, mg, lp, en, sp, sd): got[x['id']] = dict(gen=list(g), margins=list(mg)[:600])
    its = [dict(ids=ids, cap=64 if a.smoke else 600, idx=i, ref=x) for i, (x, ids) in enumerate(math_src[:2 if a.smoke else 8])]
    run(its, len(its), tm, its[0]['cap'], stops, rec); chk[lab] = got
if chk:
  json.dump(chk, open(f'{OUT}/{name}.tmax.json', 'w'))
  diff = {k: next((i for i, (p, q) in enumerate(zip(v['gen'], chk['full'][k]['gen'])) if p != q), None) for k, v in chk['short'].items()}
  log(dict(kind='tmax', identical=sum(d is None for d in diff.values()), n=len(diff), first_diff=diff))
# --- blocks
for b in a.blocks.split(','):
    cnt = BLOCKS[b]
    xs = []
    for t, n in cnt.items(): xs += [x for x in pool(t) if x['n_in'] + x['cap'] <= TL][-(1 if a.smoke else n):]
    if not xs: continue
    for i, x in enumerate(xs): x['idx'] = i
    got = {}; nl = b in ('he_rag', 'he_rricl'); st = NL if nl else stops
    def rec(x, g, mg, lp, en, sp, sd):
        stop = bool(g) and g[-1] in st
        got[x['id']] = dict(model=a.model, arm=a.arm, tag=a.tag, block=b, task=x['task'], id=x['id'], n_in=len(enc(x)), cap=x['cap'], n_tokens=len(g), hit_cap=not stop, gen_ids=list(g),
                            text=tok.decode(g[:-1] if stop and g[-1] in stops else g, skip_special_tokens=False), margins=list(mg), lps=list(lp), ents=list(en), sec_prefill=sp, sec_decode=sd)
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); B = min(BL, len(xs))
    items = [dict(ids=enc(x), cap=x['cap'], idx=x['idx'], ref=x) for x in xs]
    run(items, B, TL, max(x['cap'] for x in xs), st, rec); t1 = time.time()
    ans = [x for x in xs if x['task'] == 'lbv2']
    if ans:
        cot = {x['id']: got[x['id']] for x in ans}; got = dict(got)
        it2 = []
        for x in ans:
            p = dict(x, **T.lb_answer_prompt(x, cot[x['id']]['text'])); it2.append(dict(ids=enc(p), cap=128, idx=x['idx'] + 1000, ref=p))
        def rec2(x, g, mg, lp, en, sp, sd):
            stop = bool(g) and g[-1] in stops
            cot[x['id']].update(answer_n_tokens=len(g), answer_text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), answer_margins=list(mg), answer_ents=list(en), sec_answer=sp + sd)
        run(it2, len(it2), 4096, 128, stops, rec2)
    with open(f'{OUT}/{name}.jsonl', 'a') as f:
        for r in got.values(): f.write(json.dumps(r) + '\n')
    log(dict(kind='block', block=b, B=B, maxB_li=BL, n=len(xs), sec=t1 - t0, sec_answer=time.time() - t1, tokens=sum(r['n_tokens'] for r in got.values()), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))

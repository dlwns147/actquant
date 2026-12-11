"""[head copied from thr299.py by exec_3; see sanity399 below] E-0099 exec_2 probe, one (model, arm) per process: (1) largest B that fits, long-input (Tmax_li) and long-output (Tmax_lo) buffers, with full-batch step time;
(2) 8 greedy items at B 8 with a short vs full buffer (Tmax dependence; the full-buffer rows also compare GPU types); (3) long-input and HELMET blocks (16 items each, greedy) at max B.
  python -u thr299.py --model dense|hybrid --arm fp|kv4|kv3|kv2 --tag a100|h200|rtx [--blocks li,he_rag,...] [--smoke]  (cwd = search_tf5)"""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import tasks99 as T
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--arm', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--blocks', default='li,he_rag,he_rricl,he_qa'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--B', type=int, default=0); ap.add_argument('--diag', action='store_true'); ap.add_argument('--TL', type=int, default=0); a = ap.parse_args()
E = f'{T.X}/E-0099'; OUT = f'{E}/results/{"smoke/x3" if a.smoke else "sanity3"}'; os.makedirs(OUT, exist_ok=True); name = f'{a.model}_{a.arm}_{a.tag}'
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



# ================================================================================================ exec_3 sanity (Tmax fix)
# (1) B 1 vs max-B (8 test items among fillers), cap 1,024 tokens greedy; (2) short buffer (4,096) vs full (34,816 = long-output buffer; also the long-input buffer TL, informational);
# (3) packed storage vs the fake-quant oracle on 2 items (arms kv4 / kv2 only).
NTOK = 32 if a.smoke else 1024; NTEST = 2 if a.smoke else 8
BMAX = dict(dense=dict(fp=13, kv4=32, kv3=32, kv2=64), hybrid=dict(fp=64, kv4=128, kv3=128, kv2=128))[a.model][a.arm]
if a.smoke: BMAX = min(BMAX, 4)
math_src = [(x, enc(x)) for x in pool('math')[-64:]]
test = math_src[:NTEST]; fillers = math_src[NTEST:]


def gen(src, B, Tmax, cap):
    """greedy; src = [(x, ids)] -> {slot: generated ids} (slot = position in src)."""
    got = {}
    def rec(x, g, mg, lp, en, sp, sd): got[x['slot']] = list(g)
    its = [dict(ids=ids, cap=cap, idx=i, ref=dict(x, slot=i)) for i, (x, ids) in enumerate(src)]
    run(its, B, Tmax, cap, (), rec)
    return got


def first_diff(p, q):
    return next((i for i, (u, v) in enumerate(zip(p, q)) if u != v), None if len(p) == len(q) else min(len(p), len(q)))


res = dict(model=a.model, arm=a.arm, tag=a.tag, ntok=NTOK, ntest=NTEST, bmax=BMAX, tref=34816, info=info, attn=info['attn'], items=[x['id'] for x, _ in test])
t0 = time.time()
if os.environ.get('SANITY_LIMIT') == '1':     # longest eligible LongBench v2 item, reasoning cap 1,024, buffer = the model's limit (minimum headroom 9 dense / 6 hybrid tokens), then the answer call (4,096 buffer)
    el = sorted(json.load(open(f'{ITEMS}/lbv2.json')), key=lambda x: -x['n_in']); x = el[0]; ids = enc(x)
    assert len(ids) == x['n_in'], (len(ids), x['n_in'])
    g = gen([(x, ids)], 1, TL, 1024)[0]
    ans = dict(x, **T.lb_answer_prompt(x, tok.decode(g[:-1] if g and g[-1] in stops else g, skip_special_tokens=False)))
    g2 = gen([(ans, enc(ans))], 1, 4096, 128)[0]
    json.dump(dict(model=a.model, arm=a.arm, tag=a.tag, id=x['id'], n_in=len(ids), Tmax=TL, headroom=TL - len(ids) - 1024, n_gen=len(g), hit_cap=not (g and g[-1] in stops), n_ans=len(g2), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                   gen_head=tok.decode(g[:60]), answer=tok.decode(g2), pred=T.lb_extract(tok.decode(g2)), gold=x['gold'], wall_s=time.time() - t0), open(f'{OUT}/{name}.limit.json', 'w'), indent=1)
    print('LIMIT', open(f'{OUT}/{name}.limit.json').read(), flush=True); sys.exit(0)
base = {}
ONLY_STORAGE = os.environ.get('SANITY_ONLY_STORAGE') == '1'
if not ONLY_STORAGE:
    for i, tt in enumerate(test): base[i] = gen([tt], 1, TO, NTOK)[0]            # B 1 reference, buffer TO
    res['len_tokens'] = [len(base[i]) for i in base]; res['ended_early'] = [len(base[i]) < NTOK for i in base]; print('B1 done', time.time() - t0, flush=True)
    fl = [fillers[j % len(fillers)] for j in range(max(0, BMAX - NTEST))]
    mix = gen(fl[:BMAX // 3] + test + fl[BMAX // 3:], BMAX, TO, NTOK); k0 = len(fl[:BMAX // 3])
    res['B1_vs_maxB'] = dict(B=BMAX, first_diff=[first_diff(base[i], mix[k0 + i]) for i in base]); res['B1_vs_maxB']['identical'] = sum(d is None for d in res['B1_vs_maxB']['first_diff'])
    print('maxB done', time.time() - t0, res['B1_vs_maxB'], flush=True)
    tm = {}
    for lab, T_ in (('short4096', 4096), ('full34816', TO), (f'TL{TL}', TL)):
        if lab == 'full34816': tm[lab] = {i: base[i] for i in base}                  # same buffer as the B 1 reference, B differs: reuse B 8 below
        try: g = gen(test, len(test), T_, NTOK); tm[lab] = {i: g[i] for i in g}
        except torch.OutOfMemoryError as e:                      # dense packed arms allocate rows in slices of 32: kv4 at Tmax 40,960 does not fit an A100-80GB (exec_2 finding 4)
            tm.pop(lab, None); res.setdefault('tmax_oom', {})[lab] = str(e)[:120]; gc.collect(); torch.cuda.empty_cache()
            if a.model == 'dense': eng.free()
    res['tmax'] = {lab: dict(first_diff_vs_full34816=[first_diff(tm[lab][i], tm['full34816'][i]) for i in tm[lab]]) for lab in tm}
    for lab in res['tmax']: res['tmax'][lab]['identical'] = sum(d is None for d in res['tmax'][lab]['first_diff_vs_full34816'])
    res['b1_vs_b8_same_buffer'] = dict(identical=sum(first_diff(base[i], tm['full34816'][i]) is None for i in base))
    print('tmax', {k: v['identical'] for k, v in res['tmax'].items()}, flush=True)
    json.dump(dict(res, gens=dict(base={str(i): base[i] for i in base}, short={str(i): tm['short4096'][i] for i in tm['short4096']})), open(f'{OUT}/{name}.sanity.json', 'w'))


# ---- (3) stored K / V vs the fake-quant oracle (kv4 / kv2)
if a.arm in ('kv4', 'kv2'):
    bits = 4 if a.arm == 'kv4' else 2
    tp = sorted(math_src, key=lambda p: -len(p[1]))[:2]
    if a.model == 'hybrid':
        from e61 import fq_asym, fq_masked
        import hyb93hp as HP
        chk = {}
        for ti, (x, ids) in enumerate(tp):
            with torch.no_grad(), rt.context():
                c1, _ = HP.EngineR(model, kvb={i: bits for i in att}, pace_on=False).prefill(ids)
            for i in att:
                K = HP.rot(c1.layers[i].keys[0]); V = HP.rot(c1.layers[i].values[0]); n = K.shape[1] // 32 * 32; K, V = K[:, :n], V[:, :n]
                k2 = Q.qunpack(*Q.qpack(K.transpose(1, 2), bits), bits).transpose(1, 2); v2 = Q.qunpack(*Q.qpack(V, bits), bits)
                chk[f'{ti}|{i}'] = dict(n=n, k_differ=int((k2 != fq_masked(K[None], bits, 32, -2, None)[0]).sum()), v_differ=int((v2 != fq_asym(V[None], bits, 32, -1)[0]).sum()))
            del c1
        res['storage'] = dict(kind='hybrid: real prefill K / V (rotated) through the engine pack / unpack codec vs e61 fq_masked / fq_asym (accept93hq (a1))', n_len=[len(p[1]) for p in tp], per=chk,
                              all_zero=all(v['k_differ'] == 0 and v['v_differ'] == 0 for v in chk.values()))
    else:
        import types, engine93sp3 as SP3, engine93x as X, engine93sp2 as SP2, fake93k3 as FK3
        s93 = open(os.environ['E93'] + '/code/accept93sp3.py').read()
        ns = dict(torch=torch, np=__import__('numpy'), X=X, SP3=types.SimpleNamespace(Engine=SW.Engine, unpack_words=SP3.unpack_words), SP2=SP2, FK3=FK3)
        src3 = s93[s93.index('def deq('):s93.index('ev, cfg = E85.build_ev()')]
        k_ = "d = (vpk.float() - vf.float()).abs()"; assert k_ in src3
        src3 = src3.replace(k_, k_ + "; r['v_bad'] = [(int(h), int(t_)) for h, t_ in torch.nonzero(d.amax(-1) > 0).tolist()][:8]")   # exec_3 diagnostic: (head, position) of every differing V row
        exec(src3, ns)
        M_ = 8 if a.smoke else 24; tests3 = [dict(ids=ids, test=j, idx=100000 + j, cap=M_) for j, (x, ids) in enumerate(tp)]
        fe = FK3.Engine(model); FKR = {}
        for t in tests3:
            got = {}; fe.alloc(1, len(t['ids']) + M_ + 16)
            fe.run([t], M_, greedy=True, seed=93, on_done=lambda it, r: got.update(r), stops=(), log=lambda m: None); fe.free(); FKR[t['test']] = dict(gen=got['gen_ids'])
        del fe; torch.cuda.empty_cache()
        st = ns['storage_check'](model, tests3, FKR, M_)
        res['storage'] = dict(kind='dense: accept93sp3.storage_check (packed engine storage, dequantised, vs fake rule on the same raw K / V), forced decode steps M', M=M_, n_len=[len(t['ids']) for t in tests3],
                              summary=st['summary'], v_mismatch=[{k: r[k] for k in ('test', 'n', 'N', 'layer', 'v_n', 'v_exact', 'v_maxabs', 'v_bad')} for r in st['per'] if r.get('v_maxabs', 0) > 0],
                              k_mismatch=[{k: r[k] for k in ('test', 'n', 'N', 'layer', 'k_n', 'k_exact', 'k_maxabs')} for r in st['per'] if r.get('k_maxabs', 0) > 0], all_zero=st['summary']['k_maxabs'] == 0.0 and st['summary']['v_maxabs'] == 0.0 if st['summary']['k_maxabs'] is not None else None)
        print('storage', st['summary'], flush=True)
res['wall_s'] = time.time() - t0; res['peak_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
json.dump(res, open(f'{OUT}/{name}.sanity{"_storage" if ONLY_STORAGE else ""}.json', 'w'), indent=1)
if ONLY_STORAGE: sys.exit(0)
print('SANITY', json.dumps({k: res[k] for k in ('B1_vs_maxB', 'tmax', 'b1_vs_b8_same_buffer') } | dict(storage=res.get('storage', {}).get('all_zero'))), flush=True)

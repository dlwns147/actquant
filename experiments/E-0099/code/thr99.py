"""E-0099 exec_1 throughput probe: one (model, arm) per process; blocks lo_think (16, sampled), lo_proc (16, greedy), li (16, greedy; LongBench v2 adds the 128-token answer call).
  python -u thr99.py --model dense|hybrid --arm fp|kv4|kv3|kv2 [--smoke]   (cwd = search_tf5; env of the engine + code/ on PYTHONPATH)
Rows (generated text, tokens, margins, entropies, log-probs, timing) -> results/probes/thr/<model>_<arm>.jsonl; blocks -> <model>_<arm>.blocks.jsonl."""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import tasks99 as T
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--arm', required=True); ap.add_argument('--B', type=int, default=16); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--think_cap', type=int, default=10240); a = ap.parse_args()
E = f'{T.X}/E-0099'; OUT = f'{E}/results/{"smoke" if a.smoke else "probes/thr"}'; os.makedirs(OUT, exist_ok=True); name = f'{a.model}_{a.arm}'
ITEMS = f'/SSD/actquant_rloop/E-0099/items/{a.model}'
BLOCKS = dict(lo_think=dict(math=6, lcb=5, zebra=5), lo_proc=dict(countdown_8k=6, travel_8k=5, path_2k=5), li=dict(html_2k=4, lbv2=4, ru_mk3=2, ru_vt=2, ru_cwe=2, ru_qa2=2))
blocks = {}
for b, cnt in BLOCKS.items():
    blocks[b] = []
    for t, n in cnt.items():
        el = json.load(open(f'{ITEMS}/{t}.json')); pool = [x for x in el if x['split'] == 'judge']; pool = pool if len(pool) >= n else el
        for x in pool[-n:]: blocks[b].append(dict(x, task=t))
blocks['lo_think'] = [dict(x, cap=min(x['cap'], a.think_cap)) for x in blocks['lo_think']]   # probe only: lengths censored here (registered cap 32768), <= 6 GPU-h
if a.smoke: blocks = dict(li=[blocks['li'][0], blocks['li'][4]], lo_think=[dict(blocks['lo_think'][0], cap=256)])
for i, x in enumerate(x for v in blocks.values() for x in v): x['idx'] = i
from transformers import AutoTokenizer
t00 = time.time()
if a.model == 'dense':
    import engine85 as E85, engine93x as XX, engine93sp as SP, engine93sw as SW, kvlayout as KL, k93w4 as W
    path = '/SSD/huggingface/Qwen/Qwen3-8B'; tok = AutoTokenizer.from_pretrained(path)
    ev, cfg = E85.build_ev(); L = 36; bits = dict(fp=16, kv4=4, kv3=3, kv2=2)[a.arm]
    arch = dict(q=dict(w={l: [16 if a.arm == 'fp' else 4] * L for l in cfg['linear']}, k=[[bits, 128]] * L, v=[[bits, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
    if a.arm == 'fp':
        model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache(); eng = XX.Engine(model, mode='fp'); info = dict(engine='e93x-fp')
    else:
        with W.capture() as cap: model = ev.sample(arch)
        ev.awq_tm.master = None; ev.awq_tm = None; W.attach(model, cap.rec, keep_fake=False); del cap; torch.cuda.empty_cache()
        KV = SP.set_arch_kv(model, None); info = dict(engine='e93sw', kv_bytes_per_token=KL.kv_bytes_per_token(KV, 'sp3')); eng = SW.Engine(model)
    attn = model.config._attn_implementation; stops = (151645, 151643)
else:
    import engine97 as E97, arms68 as R, mathscore as M, hyb93b as H
    from sampler import SEED_BASE, reference_warpers, inverse_cdf
    path = os.environ['M4B']; model, tok = R.load_model(path); tok.padding_side = 'left'; fp = a.arm == 'fp'
    ws = R.set_weights(model, 'bf16' if fp else 'awqgptq4')
    if not fp:
        import engine93hq as Q
        sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); sw.check(); sw.drop_fake()
    del ws
    for q in model.parameters(): q.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache(); rt = R.ArmRuntime(model, 'a0', None); att = H.Engine(model).att
    attn = model.config._attn_implementation; warp = reference_warpers(); stops = (tok.eos_token_id,); info = dict(engine='hyb93b-fp' if fp else 'e97-kv2' if a.arm == 'kv2' else 'e93hq')
info.update(attn=attn, load_s=time.time() - t00, model_gib=torch.cuda.memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(0))
print(name, info, flush=True)
fn = f'{OUT}/{name}.jsonl'
enc = lambda x: tok(T.template(tok, x), add_special_tokens=False).input_ids


def run(items, greedy, cap_max, rec):
    """items: dict(ids, cap, idx, ref). rec(item_ref, gen_ids, signals, sec_prefill, sec_decode)"""
    B = min(a.B, len(items))
    if a.model == 'dense':
        eng.alloc(B, max(len(i['ids']) for i in items) + cap_max)
        eng.run(items, cap_max, greedy=greedy, seed=99099, on_done=lambda it, r: rec(it['ref'], r['gen_ids'], r['margins'], r['lps'], r['ents'], r['sec_prefill'], r['sec_decode']), stops=stops, log=lambda m: print(m, flush=True))
        pk = eng.kv_packed_bytes() if hasattr(eng, 'kv_packed_bytes') else None
        eng.free(); return B, pk
    for i in items: i.update(stops=stops, key=i['idx'], marg=[], ent=[], lp=[], t0=None, gen=torch.Generator().manual_seed(SEED_BASE + i['idx']))
    def choose(lg, it, n):
        it['t0'] = it['t0'] or time.time()
        s = lg.float().reshape(1, -1); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
        it['ent'].append(round(float(-(lp.exp() * lp).sum()), 3)); it['marg'].append(round(float(tv[0, 0] - tv[0, 1]), 2))
        if greedy: j = int(s.argmax()); it['lp'].append(round(float(lp[0, j]), 3)); return j
        pr = torch.softmax(warp(None, s), -1); u = torch.rand(1, generator=it['gen'], dtype=torch.float64)
        j = int(inverse_cdf(pr, u)[0]); it['lp'].append(round(float(torch.log(pr[0, j].clamp_min(1e-30))), 3)); return j
    Tmax = ((max(len(i['ids']) for i in items) + cap_max + 16 + 511) // 512) * 512
    fp = a.arm == 'fp'
    eng_ = H.Engine(model, kvb=None, pace_on=False) if fp else E97.EnginePKQ97(model, kvb={i: (2, 2) for i in att}, pace_on=False, graph=False, pace=None) if a.arm == 'kv2' else Q.EnginePKQ(model, kvb={i: dict(kv4=4, kv3=3)[a.arm] for i in att}, pace_on=False, graph=False, pace=None)
    if fp: eng_.pad_id = M.EOT
    start = time.time()
    def done(it): rec(it['ref'], it['_gen'], it['marg'], it['lp'], it['ent'], (it['t0'] - start) / B, time.time() - it['t0'])
    with torch.no_grad(), rt.context(): eng_.run(items, B, Tmax, choose, on_done=done, log=lambda m: print(m, flush=True))
    sl = getattr(eng_, '_slices', []); pk = eng_.layout_bytes(sl)['kv'] if (not fp and sl) else None
    del eng_; gc.collect(); torch.cuda.empty_cache(); return B, pk


for b, xs in blocks.items():
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); got = {}
    cap_max = max(x['cap'] for x in xs)
    items = [dict(ids=enc(x), cap=x['cap'], idx=x['idx'], ref=x) for x in xs]
    def rec(x, g, mg, lp, en, sp, sd, call=1):
        stop = bool(g) and g[-1] in stops
        got[x['id']] = dict(model=a.model, arm=a.arm, block=b, task=x['task'], id=x['id'], idx=x['idx'], n_in=len(enc(x)), cap=x['cap'], call=call, n_tokens=len(g), hit_cap=not stop, gen_ids=list(g),
                            text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), margins=list(mg), lps=list(lp), ents=list(en), sec_prefill=sp, sec_decode=sd)
    B, pk = run(items, b != 'lo_think', cap_max, rec)
    t1 = time.time(); ans = [x for x in xs if x['task'] == 'lbv2']
    if ans:
        cot = {x['id']: dict(got[x['id']]) for x in ans}
        it2 = []
        for x in ans:
            p = dict(x, **T.lb_answer_prompt(x, cot[x['id']]['text'])); it2.append(dict(ids=enc(p), cap=128, idx=x['idx'] + 1000, ref=p))
        def rec2(x, g, mg, lp, en, sp, sd):
            stop = bool(g) and g[-1] in stops
            cot[x['id']].update(answer_n_in=len(enc(x)), answer_n_tokens=len(g), answer_text=tok.decode(g[:-1] if stop else g, skip_special_tokens=False), answer_margins=list(mg), answer_ents=list(en), sec_answer=sp + sd)
        run(it2, True, 128, rec2); got.update(cot)
    with open(fn, 'a') as f:
        for r in got.values(): f.write(json.dumps(r) + '\n')
    blk = dict(model=a.model, arm=a.arm, block=b, B=B, n=len(xs), sec=t1 - t0, sec_answer=time.time() - t1, tokens=sum(r['n_tokens'] for r in got.values()), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_packed_bytes=pk, **info)
    with open(f'{OUT}/{name}.blocks.jsonl', 'a') as f: f.write(json.dumps(blk, default=str) + '\n')
    print('BLOCK', json.dumps(blk, default=str), flush=True)

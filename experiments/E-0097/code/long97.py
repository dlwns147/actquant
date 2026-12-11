"""E-0097 exec_5 arm 4: per-component dNLL_long on the 48 fp calibration traces (score97 teacher-forced rule). Usage: long97.py <shard 0|1> [n_traces limit for smoke]
Component = attention layer j (0..7) K or V at width w in {2,3,4}; all else as deployed (W4 awqclipstd, fp32 state, other KV fp). Per trace: mean over ALL generated tokens
(capped traces kept to their cap) of lp_fp - lp_q; also first-1,024 mean, and the means of four equal quarters of the trace. Rows -> /SSD/actquant_rloop/E-0097/long/shard<k>.jsonl (resume by (trace, comp))."""
import json, os, sys, time, torch
import lib97 as L, hyb93b as H, score97 as S
shard = int(sys.argv[1]); lim = int(sys.argv[2]) if len(sys.argv) > 2 else 0
OUT = '/SSD/actquant_rloop/E-0097/long'; os.makedirs(OUT, exist_ok=True); fn = f'{OUT}/shard{shard}{"_smoke" if lim else ""}.jsonl'
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl')]
its = {x['id']: x for x in json.load(open(os.environ['E97'] + '/results/items/calib48.json'))}
model, tok, rt, wck = L.load(); att = H.Engine(model).att
order = sorted(range(len(rows)), key=lambda i: len(rows[i]['gen_ids']))
mine = [i for k, i in enumerate(order) if k % 2 == shard]
if lim: mine = mine[:lim]
comps = [(j, p, w) for j in range(8) for p in 'KV' for w in (2, 3, 4)]
done = {(r['trace'], r['layer_j'], r['part'], r['w']) for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
print('shard', shard, 'traces', [(i, len(rows[i]['gen_ids'])) for i in mine], 'wcheck', wck, 'done', len(done), flush=True); t00 = time.time()
for i in mine:
    r = rows[i]; x = its[r['id']]
    pid = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(pid) == r['prompt_len'], (len(pid), r['prompt_len'])
    ids = pid + r['gen_ids']; Lp = len(pid); m = len(r['gen_ids'])
    t0 = time.time(); lpf = S.lp_pass(model, ids, Lp); print('trace', i, r['id'], 'len', m, 'fp pass', f'{time.time() - t0:.1f}s', 'mean lp_fp', float(lpf.mean()), flush=True)
    for c in comps:
        if (i, c[0], c[1], c[2]) in done: continue
        t0 = time.time(); d = lpf - S.lp_pass(model, ids, Lp, comp=c, att=att); q = max(1, m // 4)
        rec = dict(trace=i, id=r['id'], m=m, hit_cap=r['hit_cap'], layer_j=c[0], layer=att[c[0]], part=c[1], w=c[2], dnll_long=float(d.mean()), dnll_short=float(d[:1024].mean()),
                   quarters=[float(d[k * q:(k + 1) * q if k < 3 else m].mean()) for k in range(4)], sec=time.time() - t0)
        with open(fn, 'a') as f: f.write(json.dumps(rec) + '\n')
    print('trace', i, 'done', f'{time.time() - t00:.0f}s total', 'peak GiB', torch.cuda.max_memory_allocated() / 2 ** 30, flush=True)
print('DONE')

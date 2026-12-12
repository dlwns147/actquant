"""E-0106 exec_1 runner: one arm, one or more cells, on the fast packed engine (engine98i g32 for the smoke; engine98j with E98_KVG=128 for
production: set E98_KVG in the environment and engine98j is imported first). One process = one model load + one engine; each cell is one
engine98i.run (largest multiple of MF that fits, D-070 / D-077), its own Tmax.
Prefill: engine98i's batch-1 prefill of the whole prompt (one HF forward, logits of the last token only; KV packed into the arena at join, state
handed to the state store at prompt end: KIVI g residual rule, S5 codes of the prompt-end state). Then batched decode.
Decoding: thinking cells (LCB, ZebraLogic) = production sampler (T 1, top-k 20, top-p 0.95; per-item seed = hash of the item id, the same in every
arm); non-thinking cells (LongProc, RULER, HELMET, LongBench v2) = greedy (official RULER / HELMET decoding). HELMET RAG / re-rank / ICL stop at
any newline token (stop_new_line); LongBench v2: the official two calls (CoT, cap 1024; answer, cap 128, document omitted), both on this arm.
Rows: results[/smoke]/rows/<cell>/<arm>.jsonl (resumable by id); margins / entropies per token: results/raw/margins/... (gitignored).
  python run106.py --arm A0|K4|K3|K2|S5|K2S5 --cells lo|ruler|helmet|lbv2|<cell>[,..] [--smoke] [--capmax C] [--n N] [--B B]"""
import os, sys
if os.environ.get('E98_KVG'): import engine98j  # noqa: F401  (first: switches the KV group before engine98i / hyb93b)
import engine98i as EI
import engine98f as EF
import argparse, gc, json, time
import torch
import hyb93b as H, packed98 as P, lib97, mathscore as M
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common106 as C
import tasks99 as T

NLGROUPS = ('rag', 'icl', 'rerank')


class Greedy:
    """argmax; records entropy, top-1 - top-2 logit margin and the chosen token's log-prob (same fields as EI.Sampler 'prod')."""
    def __call__(s, lg, rows):
        S = lg.float().reshape(lg.shape[0], -1); lp = torch.log_softmax(S, -1); ent = -(lp.exp() * lp).sum(-1)
        tv, ti = torch.topk(S, 2, -1)
        res = torch.stack([ent.double(), (tv[:, 0] - tv[:, 1]).double(), lp.gather(1, ti[:, :1])[:, 0].double(), ti[:, 0].double()], 1).cpu()
        out = []
        for r, x in enumerate(rows):
            if x is None: out.append(None); continue
            it = x[0]; it['ent'].append(float(res[r, 0])); it['marg'].append(float(res[r, 1])); it['lp'].append(float(res[r, 2])); out.append(int(res[r, 3]))
        return out


def expand(spec):
    out = []
    for c in spec.split(','):
        out += C.GROUPS.get(c, [c])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=list(C.ARMS)); ap.add_argument('--cells', required=True)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--capmax', type=int, default=0); ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--B', type=int, default=0); ap.add_argument('--out', default=''); ap.add_argument('--no-graph', action='store_true')
    a = ap.parse_args()
    out = a.out or f'{C.E}/results/{"smoke/" if a.smoke else ""}rows'; raw = f'{C.RAW}/{"smoke_" if a.smoke else ""}margins'
    t00 = time.time()
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, pick, state = C.ARMS[a.arm]
    eng, ctx = EI.build(model, tok, att, label, pick, state, graph=not a.no_graph)
    st = eng.state_store
    sb = st.bytes_per_seq() if (st is not None and hasattr(st, 'bytes_per_seq')) else C.state_bytes_fp32(model)
    if st is not None: st.slices = []
    engine = f'e98j-g{P.G}' if os.environ.get('E98_KVG') else f'e98i-g{P.G}'
    base_stops = {M.IM_END, tok.eos_token_id}
    NL = None
    print(f'[e106 {a.arm}] {engine} kv {label} state {state} state_bytes {sb} wcheck {wck} MF {EF.MF} ready {time.time() - t00:.0f}s', flush=True)

    def enc(x): return tok(x['prompt'] if 'prompt' in x else T.template(tok, x), add_special_tokens=False).input_ids

    def gen_run(its, smp, tag):
        Tmax = P.up(max(len(i['ids']) + i['cap'] for i in its) + 16, 512)
        B = a.B
        if not B:
            free = torch.cuda.mem_get_info()[0]; per = P.seq_bytes(eng, P.up(Tmax, 1024)) + 0.05 * 2 ** 30 + (sb if st is not None else 0)
            Lp = max(len(i['ids']) for i in its)
            head = (10 + (6 if st is not None else 0) + 2 * ((Lp + 8191) // 8192)) * 2 ** 30     # + 2 GiB per 8K of the longest prompt (batch-1 prefill)
            B = max(EF.MF, int((free - head) / per) // EF.MF * EF.MF)
        B = min(B, len(its))
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.no_grad(), rt.context(), ctx(): res = eng.run(its, B, Tmax, smp, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
        sec = time.time() - t0
        rec = dict(tag=tag, n=len(its), B=B, Tmax=Tmax, sec=sec, calls=res['calls'], moves=res['moves'], tiers=res.get('tiers'), in_tokens=sum(len(i['ids']) for i in its),
                   gen_tokens=sum(len(i['_gen']) for i in its), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, graph=eng.graph_info)
        rec['tok_per_s'] = rec['gen_tokens'] / sec
        if st is not None: st.slices = []
        gc.collect(); torch.cuda.empty_cache()
        return rec

    def text_of(it):
        g = it['_gen']; stop = bool(g) and g[-1] in it['stops']
        return tok.decode(g[:-1] if stop and g[-1] in base_stops else g, skip_special_tokens=False), stop

    for cell in expand(a.cells):
        fi = C.item_file(cell, a.smoke)
        if not os.path.exists(fi): print(f'[e106 {a.arm}] {cell}: no items ({fi}), skipped', flush=True); continue
        xs = json.load(open(fi))
        if a.n: xs = xs[:a.n]
        os.makedirs(f'{out}/{cell}', exist_ok=True); os.makedirs(f'{raw}/{cell}', exist_ok=True)
        fn = f'{out}/{cell}/{a.arm}.jsonl'
        done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
        xs = [x for x in xs if x['id'] not in done]
        if not xs: continue
        think = bool(xs[0].get('think')); nl = (xs[0].get('meta') or {}).get('group') in NLGROUPS
        if nl and NL is None: NL = {i for i in range(len(tok)) if '\n' in tok.decode([i])} | base_stops
        stops = NL if nl else base_stops
        its = [dict(ids=enc(x), cap=min(x['cap'], a.capmax) if a.capmax else x['cap'], key=k, x=x, stops=stops, ent=[], marg=[], lp=[],
                    gen=torch.Generator().manual_seed(C.seed_of(x['id']))) for k, x in enumerate(xs)]
        rec = gen_run(its, EI.Sampler('prod') if think else Greedy(), 'main')
        recs = [rec]
        if C.task_of(cell) == 'lbv2':                                   # official second call (answer), document omitted
            its2 = []
            for it in its:
                p = dict(it['x'], **T.lb_answer_prompt(it['x'], text_of(it)[0]))
                its2.append(dict(ids=enc(p), cap=128, key=it['key'], x=it['x'], first=it, stops=base_stops, ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(1)))
            recs.append(gen_run(its2, Greedy(), 'answer'))
            for it2 in its2:
                it2['first']['answer'] = it2
        with open(fn, 'a') as f, open(f'{raw}/{cell}/{a.arm}.jsonl', 'a') as fr:
            for it in its:
                x, g = it['x'], it['_gen']; text, stop = text_of(it); n_in = len(it['ids'])
                r = dict(exp='E-0106', engine=engine, kvg=P.G, cell=cell, task=C.task_of(cell), L=C.len_of(cell), arm=a.arm, id=x['id'], doc=x['doc'], n_in=n_in,
                         cap=it['cap'], n_gen=len(g), hit_cap=not stop, loop=C.loop_flag(g), think=think, text=text, margins=C.summ(it['marg']), ents=C.summ(it['ent']),
                         kv_bytes=C.kv_bytes(eng, n_in + len(g)), kv_bytes_in=C.kv_bytes(eng, n_in), state_bytes=sb, B=rec['B'], Tmax=rec['Tmax'], smoke=a.smoke)
                ans = None
                if 'answer' in it:
                    ans, st2 = text_of(it['answer']); r.update(answer_text=ans, answer_n_gen=len(it['answer']['_gen']), answer_hit_cap=not st2)
                r['bytes'] = r['kv_bytes'] + sb
                try: r['score'] = C.score(cell, x, text, ans)
                except Exception as e: r['score'] = None; r['score_err'] = repr(e)[:300]
                f.write(json.dumps(r) + '\n')
                fr.write(json.dumps(dict(id=x['id'], marg=[round(v, 2) for v in it['marg']], ent=[round(v, 3) for v in it['ent']], gen_ids=g)) + '\n')
        for rc in recs:
            open(f'{out}/{cell}/timing_{a.arm}.jsonl', 'a').write(json.dumps(dict(rc, cell=cell, arm=a.arm, engine=engine, kv=label, state=str(state),
                                                                             capmax=a.capmax, gpu=torch.cuda.get_device_name(0), e98i=eng.e98i), default=str) + '\n')
        print(f'[e106 {a.arm}] {cell} n {len(its)} ' + ' | '.join(f"{rc['tag']} B {rc['B']} Tmax {rc['Tmax']} {rc['sec']:.0f}s {rc['tok_per_s']:.0f} tok/s peak {rc['peak_gib']:.1f} GiB" for rc in recs), flush=True)
    print(f'[e106 {a.arm}] all done {time.time() - t00:.0f}s', flush=True)


if __name__ == '__main__': main()

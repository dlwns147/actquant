"""E-0098 exec_15 packed98k = packed98j on engine98k (state codec fused into the GDN step, E98K=1) + an item POOL: --items f1,f2,..
with --name n1,n2,.. (same count) runs the sets in ONE engine run (one queue, set order), each row written to its set's file <out>/<n_i><tag>.jsonl,
so the slices stay full until the pool is empty and the low-row tail happens once per job instead of once per set. Rows: engine
'p98k-packed-<row>', e98k config. Not bitwise equal to engine98j for state rows (D-081): one contrast runs all its arms on engine98k.
Was: exec_14 packed98j = packed98i on engine98j (KV group E98_KVG, 128 for production; ring 2G; KIVI-G residual). Was: exec_13 packed98i = packed98g on engine98i (cached bf16 W4 for decode + prefill, row-count tiers, fused one-token GDN;
switches E98I_*, see engine98i). Output lines / timing records as packed98g (engine 'p98i-packed-<row>', + e98i config and tier counts).
NOT bitwise equal to engine98g (D-081): rows from this runner are a different engine; never mix them with engine98g rows in one contrast.
usage: packed98i.py --row A0|fp|A1|A2|A3|A5|S2_GGA_PW|S3_GGA44|S4_HybridQuant|Sb --rows-json <f[,f]> --out <dir> --sel smoke|all [--items f] [--tag t] [--B 0] [--cap 32768]
(--sel smoke --nitems N --cap C: the first N items at cap C, e.g. the 100-item 8K acceptance smoke.)"""
import engine98k as EK                       # exec_15: first (engine98j -> engine98i, KV group, fused state step)
import engine98j as EJ
import engine98i as EI
import engine98f as EF
import argparse, json, os, time
import torch
import hyb93b as H, packed98 as P, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE


def main():
    p = argparse.ArgumentParser(); p.add_argument('--row', required=True); p.add_argument('--rows-json', default=''); p.add_argument('--out', required=True)
    p.add_argument('--sel', required=True, choices=['smoke', 'all']); p.add_argument('--items', default=''); p.add_argument('--tag', default=''); p.add_argument('--name', default='')
    p.add_argument('--B', type=int, default=0); p.add_argument('--cap', type=int, default=32768); p.add_argument('--nitems', type=int, default=0); p.add_argument('--no-graph', action='store_true')
    a = p.parse_args()
    assert a.sel == 'smoke' or a.cap == 32768 or os.environ.get('E98I_ANYCAP') == '1'
    files = (a.items or f'{lib97.E90}/results/items/items.json').split(',')
    names = (a.name or a.row).split(',')
    assert len(names) == len(files), (names, files)
    its = []
    for si, f in enumerate(files):
        xs = json.load(open(f))
        if a.sel == 'smoke': xs = xs[:(a.nitems or 2)]
        elif a.nitems: xs = xs[:a.nitems]
        its += [(si, x) for x in xs]
    if a.row in ('A0', 'fp'): label, kv_pick, state, entry = 'U16', None, None, {}
    elif a.row == 'A1': label, kv_pick, state, entry = 'U2', None, None, {}
    elif a.row == 'Sb': label, kv_pick, state, entry = 'U4', None, 'BF16', {}
    else: label, kv_pick, state, entry = G98.resolve(a.row, a.rows_json)
    name = '+'.join(names)
    os.makedirs(a.out, exist_ok=True); fns = [f'{a.out}/{n}{a.tag}.jsonl' for n in names]; t00 = time.time()
    model, tok, rt, wck = lib97.load(fp=(a.row == 'fp')); att = H.Engine(model).att
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    impl = model.config.get_text_config()._attn_implementation
    smp = EI.Sampler('prod')
    done = [{json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set() for fn in fns]
    todo = [(si, x) for si, x in its if x['id'] not in done[si]]
    if not todo: return
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=a.cap, key=x['idx'], x=x, si=si, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for si, x in todo]
    Tmax = max(((max(len(i['ids']) for i in items) + a.cap + 16 + 511) // 512) * 512, 34304)
    B = a.B
    if not B:                                     # D-070: largest multiple of MF that fits (arenas + fp32-equivalent state + 10 GiB headroom)
        sb = eng.state_store.bytes_per_seq() if hasattr(eng.state_store, 'bytes_per_seq') else 0
        if sb: eng.state_store.slices = []
        free = torch.cuda.mem_get_info()[0]; per = P.seq_bytes(eng, P.up(Tmax, 1024)) + 0.05 * 2 ** 30 + sb
        B = max(EF.MF, int((free - (16 if sb else 10) * 2 ** 30) / per) // EF.MF * EF.MF)     # exec_11: + packed state bytes, 16 GiB margin for state rows (as test98g)
    B = min(B, len(items))

    def on_done(it):
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END
        with open(fns[it['si']], 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='p98k-packed-' + a.row, arm=names[it['si']], pool=name, path='packed', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap,
                    n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                    ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=B, MF=EF.MF, Tmax=Tmax, e98k=int(EK.ON), kvg=EJ.KVG)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[p98k-{name}] kvg {EJ.KVG} kv {label} state {state} wcheck {wck} attn {impl} MF {EF.MF} B {B} Tmax {Tmax} graph {eng.use_graph} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, Tmax, smp, on_done=on_done, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    ntok = sum(len(i['_gen']) for i in items); sec = time.time() - tg
    rec = dict(arm=name, kv=label, state=str(state), attn=impl, cap=a.cap, n=len(todo), MF=EF.MF, B=B, Tmax=Tmax, calls=res['calls'], moves=res['moves'], graph=eng.graph_info, sec=sec, tok_per_s=ntok / sec,
               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_bytes_per_seq=P.seq_bytes(eng, P.up(Tmax, 1024)), modeled_bytes_gib=entry.get('bytes_gib'), pick=entry.get('pick'), wcheck=wck, e98i=eng.e98i, kvg=EJ.KVG, tiers=res.get('tiers'), sets=names, n_by_set=[sum(1 for i in items if i['si'] == k) for k in range(len(names))])
    open(f'{a.out}/timing_{name}{a.tag}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[p98k-{name}] finished {sec:.0f}s {ntok / sec:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()

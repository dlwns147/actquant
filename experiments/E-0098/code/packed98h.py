"""exec_13 packed98h = packed98g on engine98h (W4C / PRE from env; records EH.CONFIG in timing). Was: exec_11 packed98g = packed98f with engine98g (fast state stores for S2_GGA_PW / S3_GGA44, new row Sb = U4 KV + bf16 state). E-0098 exec_10: production rows on engine98f (packed98.main's outputs and fields, faster engine).
usage: packed98f.py --row A0|fp|A1|A2|A3|A5|S2_GGA_PW|S3_GGA44|S4_HybridQuant --rows-json <f[,f]> --out <dir> --sel smoke|all [--items f] [--tag t] [--B 0] [--cap 32768]
A0 = W4 + BF16 KV (arena width 16), fp = BF16 weights + BF16 KV, A1 = uniform KV2 (E-0097 Tc_1_uniform), S4 = its rows.json pairing (U2 + 16-bit state = A1's config).
MF (env E93_MF, default 128; 64 for A0 / fp: their BF16 KV does not fit 128 slots) is recorded in every output line.
Tmax = max(prompt + cap + 16 rounded to 512, 34,304) for every row, as packed98 (exec_9)."""
import engine98h as EH                       # exec_13: engine98g + w4c (env E98H_W4C / E98H_PRE); must be imported before hyb93b
import engine98g as EG
assert EH.build is EG.build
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
    assert a.sel == 'smoke' or a.cap == 32768
    its = json.load(open(a.items or f'{lib97.E90}/results/items/items.json'))
    if a.sel == 'smoke': its = its[:(a.nitems or 2)]
    elif a.nitems: its = its[:a.nitems]
    if a.row in ('A0', 'fp'): label, kv_pick, state, entry = 'U16', None, None, {}
    elif a.row == 'A1': label, kv_pick, state, entry = 'U2', None, None, {}
    elif a.row == 'Sb': label, kv_pick, state, entry = 'U4', None, 'BF16', {}
    else: label, kv_pick, state, entry = G98.resolve(a.row, a.rows_json)
    name = a.name or a.row
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{name}{a.tag}.jsonl'; t00 = time.time()
    model, tok, rt, wck = lib97.load(fp=(a.row == 'fp')); att = H.Engine(model).att
    eng, ctx = EH.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    impl = model.config.get_text_config()._attn_implementation
    smp = EF.Sampler('prod')
    done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: return
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in todo]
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
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='p98h-packed-' + a.row, arm=name, path='packed', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap,
                    n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                    ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=B, MF=EF.MF, Tmax=Tmax)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[p98h-{name}] kv {label} state {state} wcheck {wck} attn {impl} MF {EF.MF} B {B} Tmax {Tmax} graph {eng.use_graph} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, Tmax, smp, on_done=on_done, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    ntok = sum(len(i['_gen']) for i in items); sec = time.time() - tg
    rec = dict(arm=name, kv=label, state=str(state), attn=impl, cap=a.cap, n=len(todo), MF=EF.MF, B=B, Tmax=Tmax, calls=res['calls'], moves=res['moves'], graph=eng.graph_info, sec=sec, tok_per_s=ntok / sec,
               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_bytes_per_seq=P.seq_bytes(eng, P.up(Tmax, 1024)), modeled_bytes_gib=entry.get('bytes_gib'), pick=entry.get('pick'), wcheck=wck, e98h=EH.CONFIG)
    open(f'{a.out}/timing_{name}{a.tag}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[p98h-{name}] finished {sec:.0f}s {ntok / sec:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()

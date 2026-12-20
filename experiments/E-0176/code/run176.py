"""E-0176 p1 = run169selc.py + arm row B16P (bf16 KV, label U16) beside K3P; plans via E168_PLAN (DB7 / fp32 plan). Original: E-0169 p2c = run169sel.py + p1 chunk169 import (chunk path) = run168.py + --task sel (items carry prompt_ids, cap, idx; rows = think_end statistic only). Original E-0168 docstring: E-0168 p2 scoring-path runner: run98u's main (E-0126 engine, one process, refill scheduler, MF rows) with
  --task math|zebra|ruler   prompts: math / zebra = chat template of item['user'], thinking ON, sampler 'prod' (E-0162 / E-0156 rule);
                            ruler = E-0108 tasks_tmpl.template (messages + think flag + answer prefix), GREEDY, per-item cap (item['cap']).
  --seed S                  engine seed = S + item idx (sampler.SEED_BASE); the two verdict seed ids are 162001 and 162002.
  arm row K3P               U3 KV (K3 g128) + the state plan file in env E168_PLAN ({'plan': {layer: (bits [H], w [H, K])}}).
Reference-codec execution = env E168_QUOT=1 E163_RC0=1 E168_REFFIT=1 (set by serve168.sh): gdn126s per_from fd=0 dx=0 rc=0, prompt-end encode = ref163.fit_parts.
Rows (resumable by id, one file per --name): id idx gold task seed n_tokens gen_ids hit_cap prompt_len text + sampler signals.
usage: python run168.py --row K3P --task math --seed 162001 --out DIR --items f.json [--n N] [--cap 16384] [--name NAME] [--B 0] [--no-rows]"""
import os, sys
os.environ.setdefault('E93_MF', '512')
row = sys.argv[sys.argv.index('--row') + 1]
if row in ('K3P', 'B16P'): os.environ['E126_SPLAN'] = os.environ['E168_PLAN']
import arms126; arms126.pre(row)
import engine98y                              # noqa: F401  (first: imports engine98x / u / t / ... in order)
import chunk169; chunk169.CK['on'] = int(os.environ.get('E169_CHUNK', '0'))     # p1's 128-token chunk path (E126_BP=0 E169_CHUNK=128)
if os.environ.get('E169P2_TRACE'):          # smoke only: record (layer, piece length, ctx.start, prompt_end) of every prefill state call
    from statequant.methods_ext.gga import PureWrite as _PW
    _st0 = _PW.step; TR = []
    def _st1(self, ctx):
        T = ctx.pc.inputs()['k'].shape[1]
        if T > 1: TR.append((int(ctx.layer), int(T), bool(ctx.start), bool(ctx.prompt_end)))
        return _st0(self, ctx)
    _PW.step = _st1
    import atexit, collections
    def _dump():
        by = collections.defaultdict(list)
        for l, T, st, pe in TR: by[l].append((T, st, pe))
        l0 = sorted(by)[0]; print('[trace] layers', len(by), 'calls/layer', sorted({len(v) for v in by.values()}), 'layer', l0, 'pieces', by[l0][:3], '...', by[l0][-3:], 'sum T', sum(t for t, _, _ in by[l0]), 'n starts', sum(st for _, st, _ in by[l0]), 'n prompt_end', sum(pe for _, _, pe in by[l0]), flush=True)
    atexit.register(_dump)
A100 = arms126.add()
if row in ('K3P', 'B16P'): A100.ARMS['K3P'] = ('U3', None, 'S2_GGA_PW'); A100.ARMS['B16P'] = ('U16', None, 'S2_GGA_PW')   # E-0176: B16P = bf16 KV (no KV quantisation) + the same state-plan path
import engine98u as EU
import engine98t as ET
import engine98i as EI
import engine98f as EF
import engine98j as EJ
import argparse, json, time
import torch
import hyb93b as H, gen98 as G98, lib97, mathscore as M
import sched98t
import sampler as SM
from run98t import load_items


THINK_END = None


class Greedy(ET.Sampler):
    """the prod sampler's signals (entropy, margin, log-prob) are recorded, the token is the argmax (RULER: greedy as E-0106 / E-0108)."""
    def __call__(s, lg, rows):
        out = super().__call__(lg, rows)
        am = lg.float().reshape(lg.shape[0], -1).argmax(-1).tolist()
        return [None if o is None else int(am[i]) for i, o in enumerate(out)]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--row', required=True); p.add_argument('--out', required=True); p.add_argument('--items', default='')
    p.add_argument('--n', type=int, default=0); p.add_argument('--cap', type=int, default=16384); p.add_argument('--window', type=float, default=0.0)
    p.add_argument('--name', default=''); p.add_argument('--B', type=int, default=0); p.add_argument('--no-rows', action='store_true'); p.add_argument('--no-graph', action='store_true')
    p.add_argument('--task', default='math', choices=['math', 'zebra', 'ruler', 'sel']); p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    seed = a.seed or int(os.environ.get('E126_SEED', '0')) or SM.SEED_BASE
    its = load_items(a.items, a.n)
    label, kv_pick, state, entry = G98.resolve(a.row)
    name = a.name or a.row
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{name}.jsonl'; t00 = time.time()
    done = {json.loads(l)['id'] for l in open(fn)} if (os.path.exists(fn) and not a.no_rows) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: print('[run168] nothing to do', flush=True); return
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    global THINK_END; THINK_END = tok.convert_tokens_to_ids('</think>')
    smp = Greedy('prod') if a.task == 'ruler' else ET.Sampler('prod')
    if a.task == 'ruler':
        sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0108/code')
        from tasks_tmpl import template
        ids_of = lambda x: tok(x['prompt'] if 'prompt' in x else template(tok, x), add_special_tokens=False).input_ids
        capof = lambda x: int(x['cap'])
    elif a.task == 'sel':
        ids_of = lambda x: list(x['prompt_ids'])     # chat-template ids (+ teacher reasoning prefix for the A1 selector)
        capof = lambda x: int(x['cap'])
    else:
        ids_of = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        capof = lambda x: a.cap
    items = [dict(ids=ids_of(x), cap=capof(x), key=x['idx'] if 'idx' in x else i, x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(seed + int(x.get('idx', i))))
             for i, x in enumerate(todo)]
    Tmax = ((max(len(i['ids']) + i['cap'] for i in items) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    free = torch.cuda.mem_get_info()[0]; margin = float(os.environ.get('E98T_MARGIN', '8')) * 2 ** 30; scr = EU.scratch_bytes(eng)
    fit = int((free - margin - scr) / per)
    if fit < min(EF.MF, len(items)) and not os.environ.get('E98U_REEXEC'):
        mf = max(32, fit // 32 * 32)
        print(f'[run168-{name}] MF {EF.MF} does not fit (per_row {per / 2 ** 20:.0f} MiB, free {free / 2 ** 30:.1f} GiB, scratch {scr / 2 ** 30:.2f} GiB, fit {fit}) -> re-exec at MF {mf}', flush=True)
        os.environ.update(E93_MF=str(mf), E98U_REEXEC=str(EF.MF)); os.execv(sys.executable, [sys.executable] + sys.argv)
    B = a.B or max(8, min(EF.MF, fit // 8 * 8))
    B = min(B, len(items), EF.MF)

    def on_done(it):
        if a.no_rows: return
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] in (M.IM_END, tok.eos_token_id)
        if a.task == 'sel':
            te = [i for i, t in enumerate(g) if t == THINK_END]
            with open(fn, 'a') as f:
                f.write(json.dumps(dict(id=x['id'], idx=x['idx'], seed=seed, cap=it['cap'], prefix_len=x.get('prefix_len', 0), prompt_len=len(it['ids']), n_gen=len(g), think_end=bool(te), think_end_pos=(te[0] if te else None), hit_cap=not stop, tail=g[-8:])) + '\n')
            return
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='e168-ref-' + a.row, arm=name, path='packed', bench=a.task, task=a.task, seed=seed, id=x['id'], idx=x.get('idx'), gold=x.get('gold'), cap=it['cap'],
                    cell=(x.get('cell') or (x['id'].split('|')[0] + '@' + x['id'].split('|')[1] if a.task == 'ruler' else None)), doc=x.get('doc'), n_tokens=len(g), n_gen=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), n_in=len(it['ids']),
                    margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']], ents=[round(v, 3) for v in it['ent']],
                    text=tok.decode(g[:-1] if stop and g[-1] in (M.IM_END, tok.eos_token_id) and a.task == 'ruler' else g, skip_special_tokens=False), B=B, MF=EF.MF, Tmax=Tmax)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[run168-{name}] kv {label} state {state} MF {EF.MF} B {B} Tmax {Tmax} per_row {per / 2 ** 20:.1f} MiB scratch {scr / 2 ** 30:.2f} GiB free {free / 2 ** 30:.1f} GiB graph {eng.use_graph} seed {seed} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx():
        res = sched98t.run(eng, items, B, Tmax, smp, on_done=on_done, window=a.window,
                           log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    rec = dict(arm=name, task=a.task, seed=seed, kv=label, state=str(state), cap=a.cap, n=len(todo), MF=EF.MF, B=B, Tmax=Tmax, window=a.window, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
               per_row_mib=per / 2 ** 20, scratch_gib=scr / 2 ** 30, gpu=torch.cuda.get_device_name(), kvw=chunk169.CK['w'], kvq_calls=chunk169.CK['kvq_calls'], env={k: os.environ.get(k) for k in ('E169_KVW', 'E168_QUOT', 'E163_RC0', 'E168_REFFIT', 'E168_PLAN', 'E126_SPLAN')}, **res)
    open(f'{a.out}/timing_{name}.jsonl', 'a').write(json.dumps(rec, default=str) + '\n')
    print(f'[run168-{name}] finished {res["wall"]:.0f}s {res["tok"]} tok {res["tok_per_s"]:.0f} tok/s MF {EF.MF} B {B} peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()

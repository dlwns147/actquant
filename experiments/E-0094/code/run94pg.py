"""E-0094 exec_7 runner (copy of run94.py for arm 6 progressive KV4 -> KV2 on engine93pg, switch after --s generated tokens, p 832, L = cap 16384; --memonly <json> measures peak at B 24 for the switch s instead of generating)
E-0094 exec_6 runner: thinking-mode MATH-500 on engine93sw (packed W GEMM, bitwise batch-invariant; every arm on the same engine).
One arm per process. Arm = fp16 | <tier>_<arm> (a file results/picks/<arm>.json, key 'arch'; arms uniform / knap / grid / knap_long / knap_short; arm 6
progressive is NOT run here). Items = HuggingFaceH4/MATH-500 test, positions 0..n-1 (idx = position; the first n of 500, frozen order), prompt = Qwen3 chat
template, thinking on, + E-0089's suffix; sampler = Qwen3 (greedy False), per-item seeds np.random.default_rng([89000, idx]) shared by every arm,
cap 16384; scorer = E-0074 mathscore.score_ids as finalize85 (EOT -> IM_END). Rows appended per item to <out>/<arm>.jsonl (finished ids skipped on relaunch);
per-arm record (peak, kvlayout bytes) appended to <out>/arms.jsonl.
  python -u run94.py --arm T24a_knap --out <dir> [--n 300] [--B 24] [--cap 16384] [--smoke 4 --B 8]     (cwd = search_tf5; env E-0093 env.sh + E-0094 code on PYTHONPATH)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--B', type=int, default=24); ap.add_argument('--cap', type=int, default=16384); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--tag', default=''); ap.add_argument('--s', type=int, required=True); ap.add_argument('--memonly', default=''); ap.add_argument('--slist', default='11776,11904')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
E94 = '/SSD/actquant_rloop/work/rloop/experiments/E-0094'; SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'; SEED = 89000
import mathscore as M
M.THINK_END, M.IM_END, M.EOT = 151668, 151645, 151643
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); enc = lambda s: tok(s, add_special_tokens=False).input_ids
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
ds = load_dataset('HuggingFaceH4/MATH-500', split='test'); N = a.smoke or a.n
its = [dict(id=f'math500|{i}', idx=i, gold=str(r['answer']), level=r.get('level'), subject=r.get('subject'), ids=enc(chat(r['problem'] + SUF))) for i, r in enumerate(ds) if i < N]
name = a.arm + a.tag; fn = f'{a.out}/{name}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); grp = [x for x in its if x['id'] not in done]
if not grp: print('[e94] nothing to do', fn); raise SystemExit(0)
t0 = time.time()
import engine85 as E85, engine93x as X, engine93sp as SP, engine93sw as SW, engine93pg as PG, kvlayout as KL
if a.arm == 'fp16':
    ev, cfg = E85.build_ev(); L = 36; arch = dict(q=dict(w={l: [16] * L for l in cfg['linear']}, k=[[16, 128]] * L, v=[[16, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
    model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache(); eng = X.Engine(model, mode='fp'); KLB = None; ENG = 'e93x-fp'; pk = {}
else:
    pk = json.load(open(f'{E94}/results/picks/{a.arm}.json')); arch = pk['arch']
    import k93w4 as W
    ev, cfg = E85.build_ev()
    with W.capture() as cap: model = ev.sample(arch)
    ev.awq_tm.master = None; ev.awq_tm = None; info = W.attach(model, cap.rec, keep_fake=False); del cap; torch.cuda.empty_cache()
    KV = SP.set_arch_kv(model, None); KLB = KL.kv_bytes_per_token(KV, 'sp3'); eng = PG.Engine(model, a.s, 832, a.cap); ENG = 'e93pg'
print(f'[e94] {name} ready {time.time() - t0:.0f}s engine {ENG} kvlayout {KLB} weights+other {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB todo {len(grp)}', flush=True)
if a.memonly:
    # non-weight peak of the progressive engine at B 24 as tier94 measured it for the other arms: peak_alloc - memory_allocated before eng.alloc
    g = torch.Generator().manual_seed(94); B = 24; p, L = 832, a.cap; res = []
    for s_ in [int(x) for x in a.slist.split(',')]:
        eng = PG.Engine(model, s_, p, L); eng.bench = True; torch.cuda.empty_cache(); torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        eng.alloc(B); FO = eng.formula_kv_per_row(); KB = eng.kv_packed_bytes(); M_alloc = torch.cuda.memory_allocated()
        ids = torch.randint(1000, 150000, (p,), generator=g).tolist(); eng.prefill(ids, 0)
        for r in range(1, B): eng.move(0, r, p)
        for lens, nst in (([p + s_ - 12] * B, 8), ([p + s_ - 4] * B, 8)):                 # KV4 steps, the 5th step of the 2nd group stores generated token s_ and switches
            for i in range(nst): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
        assert all(v == 1 for v in eng.phh[:B]) or s_ == 0, eng.phh[:B]
        lens = [p + L - 20] * B
        for i in range(8): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
        torch.cuda.synchronize(); pk = torch.cuda.max_memory_allocated()
        r = dict(s=s_, B=B, base_before_alloc=base, peak_alloc=pk, non_weight=pk - base, arena=KB['arena_bytes'], alloc_after=M_alloc - base, formula_kv_total=B * FO['max'], formula=FO, switch_rows=len(eng.switch_log), phases=sorted(set(eng.phh[:B])))
        res.append(r); print('[mem94pg]', json.dumps(r), flush=True); eng.free(); del eng
    json.dump(res, open(a.memonly, 'w'), indent=1); raise SystemExit(0)
B = min(a.B, len(grp)); cap = a.cap; Tm = max(len(x['ids']) for x in grp) + cap; eng.alloc(B, Tm); torch.cuda.reset_peak_memory_stats(); ts = time.time()
def on_done(it, r):
    g = r['gen_ids']; q = list(g)
    if r['stop'] == M.EOT: q[-1] = M.IM_END
    s = M.score_ids(q, it['gold'], cap, lambda t: tok.decode(t, skip_special_tokens=False))
    import numpy as np
    row = dict(arm=name, id=it['id'], idx=it['idx'], gold=it['gold'], level=it['level'], subject=it['subject'], cap=cap, B=B, correct=bool(s['correct']), ftype=s['ftype'], answer=s['answer'],
               closed_think=bool(s['think_closed']), hit_cap=bool(s['hit_cap']), unfinished=bool(s['hit_cap']), n_tokens=len(g), prompt_len=r['prompt_len'], gen_ids=g,
               margin_median=float(np.median(r['margins'])), low_margin_frac=float((np.array(r['margins']) < .5).mean()), mean_lp=float(np.mean(r['lps'])), ent_mean=float(np.mean(r['ents'])),
               t_end=time.time() - ts)
    with open(fn, 'a') as f: f.write(json.dumps(row) + '\n')
eng.run(grp, cap, greedy=False, seed=SEED, on_done=on_done, log=lambda m: print(m, flush=True))
sec = time.time() - ts; rows = [json.loads(l) for l in open(fn)]
with open(f'{a.out}/arms.jsonl', 'a') as f:
    f.write(json.dumps(dict(arm=name, engine=ENG, n_run=len(grp), B=B, Tmax=Tm, sec=sec, tokens=sum(r['n_tokens'] for r in rows if r['id'] in {x['id'] for x in grp}), peak_gib_measured=torch.cuda.max_memory_allocated() / 2 ** 30,
                            kvlayout_bytes_per_token=KLB, kv_packed=(eng.kv_packed_bytes() if hasattr(eng, 'kv_packed_bytes') else None), formula_gib=pk.get('deployed_gib'), end=time.time())) + '\n')
eng.free(); print(f'[e94] {name} finished {len(grp)} items {time.time() - t0:.0f}s', flush=True)

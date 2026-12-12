"""E-0098 exec_14 acceptance (b): FAKE-g reference for acc13's teacher-forced comparison.
usage: acc14.py <case> <out_dir> [NTOK=1024]    (env E98_KVG=128)
  gen98.FakeEngine (BF16 slot K / V overwritten with score98._fqK / _fqV at group G at the positions of the KIVI-G rule; hyb93b attention
  on the dequantized values; HF GDN; W4 = the same cached bf16 weights as engine98i) generates the 8 test items (E-0090 items 0-7, B 8,
  production sampler and seeds) and records, per step, the top-32 ids / values, the logits at 512 fixed ids and the drawn token ->
  <out>/ref_<case>.pt in acc13's format. Then `t98j.py acc13.py new <case> <out>` forces the packed engine98j to the same tokens
  (B8 and mix) and compares the logits (top-1 agreement, |dlogit|).
cases: U2 U3 U4 (KV only)."""
import engine98j as EJ                       # first
import engine98i as EI
import engine98f as EF
import json, os, sys, time
import torch
import hyb93b as H, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE

case, out = sys.argv[1:3]; NTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
assert case in ('U2', 'U3', 'U4')
os.makedirs(out, exist_ok=True); NTOP, NFIX = 32, 512
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
eng, ctx = G98.build(model, tok, att, case, None, None)
mat = EI.materialize(model)
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
mk = lambda x, cap: dict(ids=enc(x), cap=cap, key=str(x['idx']), stops=(M.IM_END,), ent=[], marg=[], lp=[], top=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])))
TEST = [str(x['idx']) for x in its[:8]]
smp = EF.Sampler('prod'); FIX = None
sig = {k: dict(ti=[], tv=[], fv=[], gen=[]) for k in TEST}


def choose(lg_row, it, n):
    global FIX
    lg = lg_row.float().view(1, -1)
    if FIX is None: FIX = torch.randperm(lg.shape[1], generator=torch.Generator().manual_seed(0))[:NFIX].to(lg.device)
    tv, ti = torch.topk(lg, NTOP, -1); fv = lg[:, FIX]
    tk = smp(lg, [(it, n)])[0]
    d = sig.get(it['key'])
    if d is not None: d['ti'].append(ti[0].cpu()); d['tv'].append(tv[0].cpu()); d['fv'].append(fv[0].cpu()); d['gen'].append(tk)
    return tk


items = [mk(x, NTOK) for x in its[:8]]
Tmax = ((max(len(i['ids']) for i in items) + NTOK + 16 + 511) // 512) * 512
torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, 8, Tmax, choose)
sec = time.time() - t
conf = dict(engine='gen98.FakeEngine (fake KV codec)', kvg=EJ.KVG, fq='score98._fqK/_fqV group %d' % EJ.KVG, target='((n-G)//G)*G', w4cache=mat, gdn='HF torch')
info = dict(sec=sec, calls=r['calls'], Tmax=Tmax, MF=EF.MF, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
torch.save(dict(sig={k: dict(ti=torch.stack(v['ti']), tv=torch.stack(v['tv']), fv=torch.stack(v['fv']), gen=v['gen']) for k, v in sig.items()},
                fix=FIX.cpu(), conf=conf, run=info, case=case, ntok=NTOK, kv=case, state='None'), f'{out}/ref_{case}.pt')
print(json.dumps(dict(case=case, mode='fake-ref', **info, lens={k: len(v['gen']) for k, v in sig.items()})), flush=True)

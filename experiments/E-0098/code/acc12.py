"""E-0098 exec_12 acceptance: one engine configuration (env E93_MF, E98H_W4C, E98H_PRE) on 8 items x NTOK, B 8 (one slice), Tmax 34,304,
production seeds, Sampler 'top2' (tokens drawn exactly as 'prod'; records the top-2 logits per step). Graph ON (production setting).
usage: acc12.py <case U2|U3|U4|A3|S2|S3|Sb> <out_dir> <tag> [NTOK=1024]
writes <out>/acc_<case>_<tag>.json = {config, timing, items: {key: {gen, top}}}; code/cmp12.py compares every tag with tag 'ref'
(engine98g default = E93_MF 128, W4C 0, PRE 0)."""
import engine98h as EH                     # first
import engine98f as EF
import json, os, sys, time
import torch
import hyb93b as H, gen98 as G98, lib97
from sampler import SEED_BASE

case, out, tag = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
os.makedirs(out, exist_ok=True); E98 = os.environ['E98']; MF = EF.MF
J = f'{E98}/results/freeze_s2/rows.json,{E98}/results/freeze_s3/rows.json,{E98}/results/freeze_s4/rows.json'
ROW = dict(A3='A3', S2='S2_GGA_PW', S3='S3_GGA44')
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
if case.startswith('U'): lab, pk, st = case, None, None
elif case == 'Sb': lab, pk, st = 'U4', None, 'BF16'
else: lab, pk, st, _ = G98.resolve(ROW[case], J)
eng, ctx = EH.build(model, tok, att, lab, pk, st, graph=True)
its = json.load(open(f'{lib97.E90}/results/items/items.json'))[:8]
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = [dict(ids=enc(x), cap=NTOK, key=str(x['idx']), top=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in its]
T = []; step0 = eng.step
def step(sl, toks):
    torch.cuda.synchronize(); t = time.time(); r = step0(sl, toks); torch.cuda.synchronize(); T.append(time.time() - t); return r
eng.step = step
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, 8, 34304, EF.Sampler('top2'))
wall = time.time() - t0
rec = dict(case=case, tag=tag, config=EH.CONFIG, kv=lab, state=str(st), ntok=NTOK, wall=wall, calls=res['calls'], step_ms_mean=1e3 * sum(T[5:]) / max(1, len(T[5:])),
           peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, graph=eng.graph_info, gpu=torch.cuda.get_device_name(), wcheck=wck,
           attn=model.config.get_text_config()._attn_implementation,
           items={i['key']: dict(gen=i['_gen'], top=i['top']) for i in items})
json.dump(rec, open(f'{out}/acc_{case}_{tag}.json', 'w'))
print(json.dumps({k: v for k, v in rec.items() if k != 'items'}), flush=True)

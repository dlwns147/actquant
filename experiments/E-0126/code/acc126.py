"""E-0126 p3 top-1 vs vLLM (D3 acceptance (b)): the packed engine (engine98y through arms126, env E126_S / E126_AUTO as run126) teacher-forced
along the same traces as a vLLM fake-quant teacher file made by jsd126.py --teacher (E-0118 p6 traces, first N, --tmax T: prompt = the pilot118
item's chat template, forced tokens = the trace's gen_ids[:T]). At every forced step: engine argmax vs the vLLM teacher's top-1, the engine's
log-prob of the teacher's top-1 vs the teacher's, the teacher's top-1 / top-2 margin at the disagreements. Batch = the N traces together (B N), graph on.
usage: acc126.py <arm> <teacher.pt> <traces.json> <items.json> <out.json> [N=8] [T=1024]"""
import os, sys
arm, tfile, trf, itf, out = sys.argv[1:6]; NT = int(sys.argv[6]) if len(sys.argv) > 6 else 8; TM = int(sys.argv[7]) if len(sys.argv) > 7 else 1024
import arms126; arms126.pre(arm)
import engine98y as EY                       # first
import engine98i as EI
import json, time
import torch
arms126.add()
import hyb93b as H, gen98 as G98, lib97
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
t0 = time.time(); eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=True); tbuild = time.time() - t0
TR = [dict(t, gen_ids=t['gen_ids'][:TM]) for t in json.load(open(trf))[:NT]]
its = {x['id']: x for x in json.load(open(itf))}
tf = torch.load(tfile, map_location='cpu', weights_only=False)
assert tf['ids'] == [t['id'] for t in TR] and tf['lens'] == [len(t['gen_ids']) for t in TR], 'teacher file does not match these traces'
TID, TLP, BASE = tf['top_ids'], tf['top_lp'], tf['base']
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = []
for j, t in enumerate(TR):
    ids = enc(its[t['id']]); assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in'])
    items.append(dict(ids=ids, cap=len(t['gen_ids']), key=str(j), stops=(), ent=[], marg=[], lp=[], top=[], gen=torch.Generator().manual_seed(j), _j=j))
GOT = {j: [] for j in range(len(TR))}
smp = EI.Sampler('prod')


def choose(lg, rows):
    tk = smp(lg, rows)
    for r, x in enumerate(rows):
        if x is None: continue
        it, n = x; j = it['_j']
        if n >= len(TR[j]['gen_ids']): continue
        f = BASE[j] + n; t1 = int(TID[f, 0]); lp = torch.log_softmax(lg[r].float(), -1)
        GOT[j].append((int(lp.argmax()), float(lp[t1]))); tk[r] = TR[j]['gen_ids'][n]
    return tk


torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, len(items), 4096, choose)
sec = time.time() - t
per = []; tot = agree = 0; dis_m = []; dlp = []
for j, t in enumerate(TR):
    g = GOT[j]; n = len(g); b = BASE[j]
    a1 = [g[i][0] == int(TID[b + i, 0]) for i in range(n)]
    m = [float(TLP[b + i, 0] - TLP[b + i, 1]) for i in range(n) if not a1[i]]
    dlp += [g[i][1] - float(TLP[b + i, 0]) for i in range(n)]
    per.append(dict(id=t['id'], n=n, ref_n=len(t['gen_ids']), top1_agree=sum(a1) / max(1, n), n_disagree=n - sum(a1),
                    first_disagree=next((i for i in range(n) if not a1[i]), None), ref_margin_at_disagree=[round(x, 4) for x in m[:20]]))
    tot += n; agree += sum(a1); dis_m += m
dl = torch.tensor(dlp)
res = dict(arm=arm, kv=lab, state=str(st), teacher=tfile, teacher_info={k: v for k, v in tf['info'].items() if k not in ('timeline', 'finish_sec', 'sim')},
           steps=tot, top1_agree=agree / max(1, tot), n_disagree=tot - agree, ref_margin_at_disagree_median=float(torch.tensor(dis_m).median()) if dis_m else None,
           ref_margin_le_0p5=sum(1 for x in dis_m if x <= 0.5), dlogprob_top1_mean_abs=float(dl.abs().mean()), dlogprob_top1_max_abs=float(dl.abs().max()),
           items=per, sec=sec, tbuild=tbuild, calls=r['calls'], info=EY.INFO, gpu=torch.cuda.get_device_name(), wcheck=wck)
json.dump(res, open(out, 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k not in ('items', 'teacher_info', 'info')}, default=str), flush=True)

"""E-0126 p8 engine oracle: top-1 agreement of two engine variants (kernel switches) on the same forced tokens.
usage: agree126.py <arm> <out.json> gen|force <ref.json> [N=128] [T=2048]
 gen   : engine (current env switches) free-runs N items (first N of E-0090 items.json) for T tokens (prod sampler, no stops); writes tokens, argmax, top-1 logprob, top1-top2 margin -> out
 force : same engine build with the env of the variant under test, teacher-forced on ref's tokens; per step argmax vs ref argmax; margin at disagreements; |dlogprob(top-1)|.
Batch = N items together (B N, graph on, E93_MF = N). Context reaches prompt + T (the packed arena is exercised beyond 256 tokens)."""
import os, sys
arm, out, mode, ref = sys.argv[1:5]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 128; T = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
os.environ.setdefault('E93_MF', str(N))
import arms126; arms126.pre(arm)
import engine98y as EY
import engine98i as EI
import json, time
import torch
arms126.add()
import hyb93b as H, gen98 as G98, lib97
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=True)
IT = os.environ.get('E126_AGREE_ITEMS', '/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json')
its = json.load(open(IT))[:N]
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
R = json.load(open(ref)) if mode == 'force' else None
if R: R = {k: ({int(a): b for a, b in v.items()} if isinstance(v, dict) else v) for k, v in R.items()}
items = [dict(ids=enc(x), cap=T, key=str(j), stops=(), ent=[], marg=[], lp=[], top=[], gen=torch.Generator().manual_seed(j), _j=j) for j, x in enumerate(its)]
TOK = {j: [] for j in range(N)}; AM = {j: [] for j in range(N)}; LP = {j: [] for j in range(N)}; MG = {j: [] for j in range(N)}
smp = EI.Sampler('prod')


def choose(lg, rows):
    tk = smp(lg, rows)
    for r, x in enumerate(rows):
        if x is None: continue
        it, n = x; j = it['_j']
        if n >= T: continue
        lp = torch.log_softmax(lg[r].float(), -1); v, i = lp.topk(2)
        AM[j].append(int(i[0])); LP[j].append(float(v[0])); MG[j].append(float(v[0] - v[1]))
        if mode == 'force': tk[r] = R['tokens'][j][n]
        else: TOK[j].append(int(tk[r]))
    return tk


t = time.time()
with torch.no_grad(), rt.context(), ctx(): eng.run(items, len(items), 4096, choose)
sec = time.time() - t
if mode == 'gen':
    json.dump(dict(tokens=TOK, argmax=AM, lp=LP, margin=MG, sec=sec, info=str(EY.INFO)), open(out, 'w'))
    print('[agree] gen done', sec, sum(len(v) for v in AM.values()), flush=True)
else:
    tot = agree = 0; dm = []; dl = []; per = []; late = [0, 0]
    for j in range(N):
        a, b = AM[j], R['argmax'][j]; n = min(len(a), len(b)); ag = [a[i] == b[i] for i in range(n)]
        tot += n; agree += sum(ag); dm += [R['margin'][j][i] for i in range(n) if not ag[i]]; dl += [abs(LP[j][i] - R['lp'][j][i]) for i in range(n)]
        late[0] += sum(ag[256:]); late[1] += max(0, n - 256)
        per.append(dict(j=j, n=n, dis=n - sum(ag), first=next((i for i in range(n) if not ag[i]), None)))
    d = torch.tensor(dl)
    res = dict(arm=arm, steps=tot, top1_agree=agree / max(1, tot), n_disagree=tot - agree, late_agree_beyond256=late[0] / max(1, late[1]), margin_le_0p5=sum(1 for x in dm if x <= 0.5),
               margin_median=float(torch.tensor(dm).median()) if dm else None, dlp_mean=float(d.mean()), dlp_max=float(d.max()), sec=sec, items=per, info=str(EY.INFO), gpu=torch.cuda.get_device_name())
    json.dump(res, open(out, 'w'), indent=1)
    print('[agree] ' + json.dumps({k: v for k, v in res.items() if k not in ('items', 'info')}), flush=True)

"""E-0169 p1 chunk path check. usage: chunktest169.py <plan.pt> <out.json> [layers_dbg=0,5,11,17,23]
Per non-verdict prompt (4 ZebraLogic E-0156 items that E-0163 captured on vLLM's real chunk path + RULER timing items of E-0168 tp_ruler48 for length): prefill in the whole-prompt path and in the 128-token chunk path of chunk169.
Reported: piece-end state = reference fit (bitwise), prompt-end stored codes chunk vs whole (unequal per width), decoded prompt-end state relative difference chunk-vs-whole and each-vs-vLLM chunk capture, logits, time."""
import os, sys, json, time
plan, outf = sys.argv[1:3]; DBGL = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0,5,11,17,23').split(',')]
os.environ['E168_PLAN'] = plan; os.environ['E126_SPLAN'] = plan; arm = 'K3P'
import arms126; arms126.pre('xx')
import engine98y as EY
import engine98k as EK
import engine98i as EI
import torch
A100 = arms126.add(); A100.ARMS['K3P'] = ('U3', None, 'S2_GGA_PW')
import chunk169 as CH
import hyb93b as H, gen98 as G98, lib97
import ref163 as RF
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False, check=False)
P = torch.load(plan, map_location='cpu')['plan']
Z = json.load(open('/SSD/actquant_rloop/E-0156/items/zebra120.json'))
cap = torch.load('/SSD/actquant_rloop/E-0163/results/chunk_' + ('G7' if 'G7' in plan else 'DB7') + '_S0.pt', map_location='cpu')   # vLLM real chunk path: prompt-end decoded state per item / layer ([H,V,K])
capids = [i if not isinstance(i, (list, tuple)) else i[0] for i in cap['items']]
enc = lambda t: tok(tok.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
byidx = {x['idx']: x for x in Z}
prompts = [(f'zebra{i}', enc(byidx[i]['user']), i) for i in capids if i in byidx]
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0108/code')
from tasks_tmpl import template
R = json.load(open('/SSD/actquant_rloop/E-0168/items/tp_ruler48.json'))
for x in R:
    ids = tok(x['prompt'] if 'prompt' in x else template(tok, x), add_special_tokens=False).input_ids
    if 3000 < len(ids) < 17000: prompts.append((x['id'], ids, None))
want = [p for p in prompts if p[2] is not None] + sorted([p for p in prompts if p[2] is None], key=lambda p: len(p[1]))
sel = [p for p in prompts if p[2] is not None] + [p for p in want if p[2] is None][::max(1, len([p for p in want if p[2] is None]) // 4)][:4]
out = dict(prompts=[], dbg=[])
def run(ids, mode):
    CH.CK['on'] = mode; CH.CK['dbg'] = bool(mode and len(ids) < 2500); CH.CK['rec'] = []
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad(), rt.context(), ctx():
        c1, lg = eng.prefill(ids)
        torch.cuda.synchronize(); dt = time.time() - t
        stt = eng.state_store
        res = dict(lg=lg.float().cpu(), O={li: v['O'].float().cpu() for li, v in stt.prefill_pw.items()}, Z={li: v[1].cpu() for li, v in stt.pre_codes.items()}, dt=dt, rec=CH.CK['rec'])
        res['kv'] = {i: (c1.layers[i].keys.cpu(), c1.layers[i].values.cpu()) for i in eng.att} if len(ids) < 2500 else None
    del c1; return res
warm = run(sel[0][1], 0); warm = run(sel[0][1], 128)
for name, ids, cid in sel:
    a = run(ids, 0); b = run(ids, 128); r = dict(name=name, L=len(ids), t_whole=a['dt'], t_chunk=b['dt'], pieces=(len(ids) + 127) // 128)
    r['logit_maxabs_chunk_vs_whole'] = float((a['lg'] - b['lg']).abs().max()); r['argmax_equal'] = bool(a['lg'].argmax() == b['lg'].argmax())
    per = {}
    for li in a['Z']:
        bits = torch.as_tensor(P[li][0]).int(); za, zb = a['Z'][li][0], b['Z'][li][0]
        for h in range(len(bits)):
            bb = int(bits[h]); d = per.setdefault(bb, [0, 0, 0.0, 0.0])
            if bb < 16: d[0] += int((za[h] != zb[h]).sum()); d[1] += za[h].numel()
            d[2] += float(((a['O'][li][0, h] - b['O'][li][0, h]) ** 2).sum()); d[3] += float((a['O'][li][0, h] ** 2).sum())
    r['stored_state_chunk_vs_whole'] = {str(k): dict(codes_unequal=v[0], codes=v[1], rel_state_diff=(v[2] / max(v[3], 1e-30)) ** .5) for k, v in per.items()}
    if cid is not None:
        k = capids.index(cid); vv = {}
        for mode, res in (('whole', a), ('chunk', b)):
            num = den = 0.0
            for li in res['O']:
                S0 = cap['layers'][k][li]['S0'].transpose(-1, -2).float()          # [H,K,V]
                bits = torch.as_tensor(P[li][0]).int(); m = (bits < 16)[:, None, None]
                num += float((((res['O'][li][0] - S0) ** 2) * m).sum()); den += float(((S0 ** 2) * m).sum())
            vv[mode] = (num / den) ** .5
        r['rel_state_diff_vs_vllm_chunk_capture'] = vv
    if b['rec']:
        bad = tot = 0
        for li, S, O in b['rec']:
            if li not in DBGL: continue
            bits = torch.as_tensor(P[li][0]).to('cuda').int(); w = P[li][1].to('cuda').float()
            ref = RF.fit_parts(S.float().contiguous(), bits, w)[0]; q = (bits != 32)[None, :, None, None]
            bad += int(((ref != O) & q).sum()); tot += int(q.expand_as(O).sum())
        r['piece_end_vs_ref163_unequal'] = [bad, tot, len(b['rec'])]
    if a['kv'] is not None:
        r['kv_cache_chunk_vs_whole_maxabs'] = max(float((a['kv'][i][0].float() - b['kv'][i][0].float()).abs().max()) for i in a['kv'])
    out['prompts'].append(r); print(json.dumps(r), flush=True); json.dump(out, open(outf, 'w'), indent=1)

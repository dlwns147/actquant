"""E-0176 p2 preflight gate pf_parity (review 1220-0935 F1). usage: parity176.py <plan F32.pt> <out.json>   (run through serve-like env: E126_BP=0 E169_CHUNK=128 E169_KVW=16, row B16P)
One long prompt (RULER timing item of E-0168, 4-9K tokens), engine built as arm 4 (label U16 = bf16 KV arena, fp32 state plan). Reported:
 (a) arm-4 chunk-path prefill (CK w=16) logits vs the whole-prompt teacher path (CK off) : max abs diff, argmax equal, kvq_calls (must be 0)
 (b) same prompt with CK w=3 (what arms 1/2 do) : max abs diff and kvq_calls > 0 (shows the gate can see a K3 prefill)
 (c) prefill KV tensors (arm-4 chunk path) dtype bf16, max abs diff vs whole-path KV; engine KV label and arena widths (decode KV bf16)
 (d) plain-HF-model forward logits vs arm 4 whole path (best effort)
Gate: kvq_calls(w=16)==0, argmax equal, diff(w=16) <= 0.25 * diff(w=3) (chunk-vs-whole numerics are not bitwise), label U16, KV dtype bf16."""
import os, sys, json
plan, outf = sys.argv[1:3]
os.environ['E168_PLAN'] = plan; os.environ['E126_SPLAN'] = plan
import arms126; arms126.pre('B16P')
import engine98y
import engine98i as EI
import torch
A100 = arms126.add(); A100.ARMS['B16P'] = ('U16', None, 'S2_GGA_PW')
import chunk169 as CH
import hyb93b as H, gen98 as G98, lib97
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve('B16P')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False, check=False)
R = json.load(open('/SSD/actquant_rloop/E-0168/items/tp_ruler48.json'))
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0108/code')
from tasks_tmpl import template
ids = None
for x in R:
    t = tok(x['prompt'] if 'prompt' in x else template(tok, x), add_special_tokens=False).input_ids
    if 4000 < len(t) < 9000: ids = t; break
out = dict(label=lab, L=len(ids), env_E169_KVW=os.environ.get('E169_KVW'))
def run(mode, w):
    CH.CK['on'] = mode; CH.CK['w'] = w; CH.CK['kvq_calls'] = 0
    with torch.no_grad(), rt.context(), ctx():
        c1, lg = eng.prefill(ids)
        kv = {i: (c1.layers[i].keys.clone(), c1.layers[i].values.clone()) for i in eng.att}
    return lg.float().cpu(), kv, CH.CK['kvq_calls']
run(0, 16); run(128, 16)
lw, kw, _ = run(0, 16); l16, k16, q16 = run(128, 16); l3, k3, q3 = run(128, 3)
d = lambda a, b: float((a - b).abs().max())
out.update(chunk_w16_vs_whole=d(lw, l16), chunk_w16_argmax_equal=bool(lw.argmax() == l16.argmax()), kvq_calls_w16=q16,
           chunk_w3_vs_whole=d(lw, l3), chunk_w3_argmax_equal=bool(lw.argmax() == l3.argmax()), kvq_calls_w3=q3,
           kv_dtype=str(k16[next(iter(k16))][0].dtype), kv_w16_vs_whole_maxabs=max(d(k16[i][0].float(), kw[i][0].float()) for i in k16), kv_w3_vs_whole_maxabs=max(d(k3[i][0].float(), kw[i][0].float()) for i in k3))
try: out['arena_widths'] = str(getattr(eng, 'specs', None) or getattr(eng, 'kv_specs', None))[:300]
except Exception as e: out['arena_widths'] = repr(e)
try:
    with torch.no_grad(): lh = model(torch.tensor([ids], device='cuda')).logits[0, -1].float().cpu()
    out['plain_hf_vs_whole'] = d(lh, lw); out['plain_hf_vs_chunk_w16'] = d(lh, l16)
except Exception as e: out['plain_hf'] = repr(e)[:300]
out['gate'] = dict(kvq0=q16 == 0, kvq_seen_w3=q3 > 0, argmax=out['chunk_w16_argmax_equal'], label=lab == 'U16', dtype='bfloat16' in out['kv_dtype'], diff=out['chunk_w16_vs_whole'] <= 0.25 * max(out['chunk_w3_vs_whole'], 1e-9))
out['gate_pass'] = all(out['gate'].values()); json.dump(out, open(outf, 'w'), indent=1); print(json.dumps(out, indent=1))

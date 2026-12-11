"""E-0098 exec_6 unit test (GPU) of gen98 against the calibration scorers on the same teacher-forced traces (calib48 fp traces, cut after NGEN generated tokens).
(a) stored: the engine's final K / V slot buffers == the scorer's quantization (score98._variants / SealKV encode_decode) applied to the raw K / V the engine itself produced (bitwise).
(b) logp: engine teacher-forced log-probs vs the scorer's (score98.lp_pass_cfg / state98.lp_batch), next to the same gap with no quantization (path floor).
(c) slots: 3 traces through B = 2 (the third joins a freed slot mid-run) == each trace alone (bitwise).
usage: test_gen98.py <out.json> [NGEN] [cases,comma]"""
import json, os, sys, time, traceback
import torch
import hyb93b as H
import score98 as S8, state98 as S98, gen98 as G, lib97

OUT = sys.argv[1]; NGEN = int(sys.argv[2]) if len(sys.argv) > 2 else 900
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att; dev = model.device
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl')]; its = {x['id']: x for x in json.load(open(os.environ['E97'] + '/results/items/calib48.json'))}
TR = []
for r in rows:
    pid = tok(tok.apply_chat_template([{'role': 'user', 'content': its[r['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    if len(r['gen_ids']) >= NGEN: TR.append(dict(id=r['id'], L=len(pid), ids=pid + r['gen_ids'][:NGEN]))
    if len(TR) == 3: break
E98 = os.environ['E98']; A = json.load(open(E98 + '/results/freeze_gs15/rows.json')); A6 = json.load(open(E98 + '/results/freeze_a6/rows.json'))['A6']['pick']
squeeze = {j: [[w, max(1, u // 40) if u < 34816 else u] for w, u in s] for j, s in A['A3']['pick']['schedule'].items()}   # A3 stage ends / 40: all stages inside the test length
CASES = dict(A3_squeezed=('A3', dict(schedule=squeeze), None), A4=('A4', A['A4']['pick'], None), A2=('A2', A['A2']['pick'], None), A6=('A6', A6, None), U3=('U3', None, None),
             S1_PACE48=('U3', None, 'S1_PACE48'), S2_GGA_PW=('U3', None, 'S2_GGA_PW'), S3_GGA44=('U3', None, 'S3_GGA44'), HQ8ef=('U3', None, (8, True)), HQ4=('U3', None, (4, False)))
want = sys.argv[3].split(',') if len(sys.argv) > 3 else list(CASES)

def run(eng, ctx, trs, B):
    """teacher-forced decode -> {trace id: log p(target) float64}."""
    items = [dict(ids=t['ids'][:t['L']], cap=t['ncap'], key=t['id'], tgt=t['ids'][t['L']:], lp=[]) for t in trs]
    def choose(lg, it, n):
        j = it['tgt'][n]; it['lp'].append(float(torch.log_softmax(lg.double(), -1)[j])); return j
    Tmax = ((max(len(t['ids']) for t in trs) + 16 + 511) // 512) * 512
    with torch.no_grad(), rt.context(), ctx(): eng.run(items, B, Tmax, choose)
    return {it['key']: torch.tensor(it['lp'], dtype=torch.float64) for it in items}

def stored_check(eng, label, pick, tr):
    """after run() on one trace: compare slot 0 with the scorer's quantizer on the engine's own raw K / V."""
    sl = eng.slices[0]; n = len(tr['ids']) - 1; L = tr['L']; out = dict(positions=n, quantized_positions=0, max_abs_diff=0.0, bitwise=True, changed_by_codec=0.0)
    sp = G.kv_specs(label, pick, att, L)
    for i in att:
        k = torch.stack([x[0] for x in eng.capture[i][:n]], 1)[None]; v = torch.stack([x[1] for x in eng.capture[i][:n]], 1)[None]; Ly = sl.cache.layers[i]
        for part, raw, buf in (('K', k, Ly.keys), ('V', v, Ly.values)):
            rot = (raw[0].float() @ eng.Hm).to(raw.dtype); exp = rot.clone()
            if sp[i]['kind'] == 'seal':
                n16 = (n // G.BL) * G.BL; t = G.t_seal(n); q = S8._seal_quantizers(sp[i], eng.hd)[part].encode_decode(raw[:, :, G.SINK:n16].to(torch.bfloat16))[0]
                exp[:, G.SINK:t] = q[:, :t - G.SINK]; nq = t - G.SINK
            else:
                pad = torch.zeros_like(raw[:, :, :1]); Tn = n + 1
                Kv, Vv, vid, Kr, Vr = S8._variants(sp[i], None, torch.cat([k, pad], 2), torch.cat([v, pad], 2), Tn, L, dev, eng.Hm)
                ids = vid(torch.tensor([n], device=dev))[0][:n]
                for m, X in enumerate(Kv if part == 'K' else Vv): exp = torch.where((ids == m)[None, :, None], X[:, :n], exp)
                nq = int((ids >= 0).sum())
            got = buf[0, :, :n]; d = (got.float() - exp.float()).abs().max().item()
            out['max_abs_diff'] = max(out['max_abs_diff'], d); out['bitwise'] &= torch.equal(got, exp); out['quantized_positions'] = max(out['quantized_positions'], nq)
            out['changed_by_codec'] = max(out['changed_by_codec'], (exp.float() - rot.float()).abs().max().item())
    return out

res = dict(wcheck=wck, traces=[(t['id'], t['L'], len(t['ids']) - t['L']) for t in TR], attn=model.config.get_text_config()._attn_implementation, cases={})
for t in TR: t['ncap'] = len(t['ids']) - t['L']
for t, c in zip(TR[1:], (NGEN // 2, NGEN // 3)): t['ncap'] = c; t['ids'] = t['ids'][:t['L'] + c]      # shorter slots-test companions
tr = TR[0]
# path floor: no quantization
eng0 = G.FakeEngine(model, None); lp0 = run(eng0, __import__('contextlib').nullcontext, [tr], 1)[tr['id']]
with torch.no_grad(), rt.context(): ref0 = S8.lp_pass_cfg(model, tr['ids'], tr['L'], {}).cpu()
res['floor'] = dict(mean_abs=float((lp0 - ref0).abs().mean()), max_abs=float((lp0 - ref0).abs().max()), mean_signed=float((ref0 - lp0).mean()))
print('floor', res['floor'], flush=True); del eng0
for name in want:
    label, pick, state = CASES[name]; t_ = time.time(); o = res['cases'][name] = dict(kv=label, state=str(state))
    try:
        eng, ctx = G.build(model, tok, att, label, pick, state, capture=True)
        solo = {tr['id']: run(eng, ctx, [tr], 1)[tr['id']]}
        o['sec_per_step_ms'] = 1e3 * (time.time() - t_) / tr['ncap']
        o['stored'] = stored_check(eng, label, pick, tr)
        eng.capture = None
        spec = G.kv_specs(label, pick, att, tr['L'])
        with torch.no_grad(), rt.context():
            if state is None: ref = S8.lp_pass_cfg(model, tr['ids'], tr['L'], spec).cpu()
            else:
                hq = state if isinstance(state, tuple) else None
                st = 'HQ' if hq else state; meth = None if hq else S98.make_method(state, model, tok)
                ref = S98.lp_batch(model, [dict(ids=tr['ids'], L=tr['L'], specs=spec, hq=hq)], st, meth)[0]
        lp = solo[tr['id']]
        o['logp'] = dict(mean_abs=float((lp - ref).abs().mean()), max_abs=float((lp - ref).abs().max()), dnll_engine=float((lp0 - lp).mean()), dnll_scorer=float((ref0 - ref).mean()))
        for t in TR[1:]: solo[t['id']] = run(eng, ctx, [t], 1)[t['id']]
        both = run(eng, ctx, TR, 2)
        o['slots'] = {i: dict(bitwise=bool(torch.equal(both[i], solo[i])), max_abs=float((both[i] - solo[i]).abs().max())) for i in solo}
    except Exception as ex:
        o['error'] = repr(ex)[:600]; traceback.print_exc()
    o['sec'] = time.time() - t_
    print(name, json.dumps(o), flush=True); json.dump(res, open(OUT, 'w'), indent=1)
    torch.cuda.empty_cache()
print('DONE')

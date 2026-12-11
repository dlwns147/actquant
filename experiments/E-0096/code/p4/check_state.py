"""p4 known answer: the recurrent state stored after prefill (what _join_rec copies into the slice) of the p4 arm (KIVI-4, rotation off, PACE48) equals, bitwise, the state of E-0096's kv2p
arm setup (KIVI-2, Hadamard on, PACE48; run96.py lines pace = calibrate_pace, EnginePKQ(pace_on=True), ArmRuntime 'a4') for the same 2 prompts; and differs from the fp32-state engine (pace_on False), the contrast.
Same process, same weights (awqgptq4 + W4Swap as run96.py); cap=1 (prefill + 1 decode step). Writes results/p4/check_state.json / .log."""
import json, os, sys, gc, torch
sys.stdout.reconfigure(line_buffering=True)
import hyb93hp as HP
_orig_had = HP.hadamard
import norot   # p4 patch (sets HP.hadamard = identity); restored per engine below
_eye = HP.hadamard
import arms68 as R, mathscore as M, hyb93b as H, engine93hq as Q
its = json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json'))[:2]
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
ws = R.set_weights(model, 'awqgptq4')
pace = R.calibrate_pace(model, tok)[0]
sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); wck = sw.check(); sw.drop_fake(); del ws
for q in model.parameters(): q.requires_grad_(False)
att = H.Engine(model).att
cap = {}
oj = Q._join_rec
def jr(s, r, c1):
    cap[(cur, r)] = {i: {n: [x.clone() for x in getattr(c1.layers[i], n).values() if torch.is_tensor(x)] for n in ('conv_states', 'recurrent_states')} for i in s.e.rec}
    return oj(s, r, c1)
Q._join_rec = jr
def choose(lg, it, n): return int(torch.argmax(lg))
def run(name, bits, rot, pace_on):
    global cur; cur = name; HP.hadamard = _orig_had if rot else _eye
    rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace if pace_on else None)
    eng = Q.EnginePKQ(model, kvb={i: bits for i in att}, pace_on=pace_on, graph=False, pace=pace if pace_on else None)
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=1, key=x['idx'], x=x, stops=()) for x in its]
    with torch.no_grad(), rt.context(): eng.run(items, 2, 4096, choose)
    del eng; gc.collect(); torch.cuda.empty_cache()
run('kv2p_setup', 2, True, True)      # E-0096 kv2p: KIVI-2, Hadamard, PACE48
run('p4', 4, False, True)             # p4: KIVI-4, no rotation, PACE48
run('fp32state', 4, False, False)     # p2 kv4norot: fp32 state
def cmp(a, b, r):
    out = dict(layers=0, bitwise_equal=True, max_abs=0.0, n_layers_differ=0)
    for i in cap[(a, r)]:
        d = False
        for n in ('conv_states', 'recurrent_states'):
            for x, y in zip(cap[(a, r)][i][n], cap[(b, r)][i][n]):
                if x.shape != y.shape or not torch.equal(x, y): d = True; out['max_abs'] = max(out['max_abs'], float((x.float() - y.float()).abs().max()))
        out['layers'] += 1; out['n_layers_differ'] += d
    out['bitwise_equal'] = out['n_layers_differ'] == 0; return out
res = dict(wcheck=str(wck), rows={str(r): dict(p4_vs_kv2p_setup=cmp('p4', 'kv2p_setup', r), p4_vs_fp32state=cmp('p4', 'fp32state', r), prompt_len=len(tok(tok.apply_chat_template([{'role': 'user', 'content': its[r]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids)) for r in range(2)})
os.makedirs('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p4', exist_ok=True)
json.dump(res, open('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p4/check_state.json', 'w'), indent=1); print(json.dumps(res, indent=1))

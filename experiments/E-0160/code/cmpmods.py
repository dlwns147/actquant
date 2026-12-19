"""E-0160 p1: is the decode codec of the unrepaired fq125 with FAST=0 already bit-equal to the repaired (repository-kernel) decode, given the same state and inputs?
Loads code52 fq125 (FAST=0) and code/rep fq125 as two modules, same real state + queue empty, same inputs for 64 steps (free running), compares the engine states bit for bit each step. Also FAST=1 vs rep."""
import sys, json, importlib.util, torch
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
dev = 'cuda'; PL = '/SSD/actquant_rloop/E-0156/planfiles/plan_STEP579.pt'
mods = dict(orig=load('fq_orig', '/SSD/actquant_rloop/E-0128/code52/fq125.py'), rep=load('fq_rep', '/SSD/actquant_rloop/E-0160/code/rep/fq125.py'))
for m in mods.values(): m.load_plan(PL)
H, K, V, HK, N = 32, 128, 128, 16, 2; res = []
for j in (0, 11, 23):
    pre = torch.load(f'/SSD/actquant_rloop/E-0160/states/pre_L{j}_c2.pt')['state'][:N].to(dev)
    out = {}
    for tag, mod, fast in (('orig_fast0', 'orig', False), ('orig_fast1', 'orig', True), ('rep', 'rep', False)):
        m = mods[mod]; m.S['fast'] = fast; m.S['lay'].clear(); m.S['q'].clear()
        ssm = torch.zeros(N + 1, H, V, K, device=dev); ssm[1:] = pre; idx = torch.arange(1, N + 1, device=dev, dtype=torch.int32)
        m.apply_prefill(ssm, idx, j)
        g = torch.Generator(device=dev).manual_seed(5 + j); A_log = torch.randn(H, device=dev, generator=g) * 0.5 - 1; dt = torch.randn(H, device=dev, generator=g) * 0.5
        traj = []
        for t in range(64):
            q = torch.randn(N, HK, K, device=dev, generator=g).bfloat16(); k = torch.randn(N, HK, K, device=dev, generator=g).bfloat16(); v = (torch.randn(N, H, V, device=dev, generator=g) * 0.5).bfloat16()
            a = torch.randn(N, H, device=dev, generator=g).bfloat16(); b = torch.randn(N, H, device=dev, generator=g).bfloat16()
            o = m.fused_decode(ssm, idx, j, A_log, a, b, dt, q, k, v); traj.append((ssm[1:].clone(), o.clone()))
        out[tag] = traj
    for a_, b_ in (('orig_fast0', 'rep'), ('orig_fast1', 'rep'), ('orig_fast0', 'orig_fast1')):
        eq_steps = sum(bool(torch.equal(x[0], y[0])) for x, y in zip(out[a_], out[b_])); first = next((i + 1 for i, (x, y) in enumerate(zip(out[a_], out[b_])) if not torch.equal(x[0], y[0])), None)
        ne = int(sum(((x[0] != y[0]).flatten(1).any(-1)).sum() for x, y in zip(out[a_], out[b_])))
        res.append(dict(layer=j, pair=f'{a_} vs {b_}', steps_state_bit_equal=eq_steps, of=64, first_unequal_step=first, unequal_row_steps=ne))
        print(json.dumps(res[-1]), flush=True)
json.dump(res, open('/SSD/actquant_rloop/E-0160/results/cmpmods.json', 'w'), indent=1)

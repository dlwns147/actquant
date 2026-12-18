"""E-0156 p3 step 2: the STEP plan's codec in the engine (fq125 MODE 0, prompt-end rounding) vs the repository's step_quant.fit on synthetic states of every layer
(plan_STEP579.pt: widths 2/4/6/8/16 and its impact factors w). Uses the hooked COPY of fq125 in code_p3/stepchk (see mkstepchk.sh)."""
import sys, torch, json
sys.path.insert(0, '/SSD/actquant_rloop/E-0156/code_p3/stepchk')
import fq125
torch.manual_seed(0); dev = 'cuda'
PLAN = '/SSD/actquant_rloop/E-0156/planfiles/plan_STEP579.pt'
fq125.load_plan(PLAN)
H, K, V = 32, 128, 128; B = 4
for j in range(24):
    bits, w = fq125.S['plan'][j]
    S = torch.randn(B, H, V, K, device=dev) * 0.05 * torch.rand(1, H, 1, 1, device=dev).exp() + torch.randn(B, H, V, K, device=dev).pow(3) * 0.01
    ssm = torch.zeros(B + 1, H, V, K, device=dev); ssm[1:] = S
    idx = torch.arange(1, B + 1, device=dev, dtype=torch.int32)
    pre = ssm[1:].clone()
    fq125.apply_prefill(ssm, idx, j)
    fq125.chk_codec(pre, ssm[1:], bits, w)
print(json.dumps(dict(test='STEP codec synthetic', plan=PLAN, per_width=fq125.CHK['acc'])))

"""E-0168 p2 prompt-end check: the prompt-end states of cap_a (4 non-verdict ZebraLogic items, E-0159 capture) encoded by
(a) the E-0067 torch fit (statecodecs.fit_codes, the encode the E-0163 engine used at the prompt end) and
(b) the engine's patched encode (fitref168.fit_codes_ref) against the frozen reference (ref163.fit_parts): unequal codes / row factors / column factors per width.
usage: pe168.py plan.pt out.json"""
import sys, json, torch
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0067/code')
import statecodecs as SC
import ref163 as RF
from fitref168 import fit_codes_ref
plan = torch.load(sys.argv[1], map_location='cpu'); cap = torch.load('/SSD/actquant_rloop/E-0159/cap/cap_a.pt', map_location='cpu'); dev = 'cuda'
R = len(cap['layers']); res = {}
for j in range(24):
    bits, w = plan['plan'][j]; bits = torch.as_tensor(bits).to(dev).int(); w = torch.as_tensor(w).to(dev).float()
    x = torch.stack([cap['layers'][r][j]['S0'] for r in range(R)]).to(dev).float().transpose(-1, -2).contiguous()      # [R,H,K,V]
    dec, rf, cc, zz = RF.fit_parts(x, bits, w)
    for tag, fn in (('torch_T', SC.fit_codes), ('engine_ref', fit_codes_ref)):
        o, z, rfull, c, integer = fn(x, bits, w)
        for h in range(bits.numel()):
            b = int(bits[h]); 
            if b >= 16: 
                d = res.setdefault(tag, {}).setdefault(b, dict(heads=0, code=0, row=0, col=0, recon=0)); d['heads'] += R
                d['recon'] += int((o[:, h] != dec[:, h]).sum()); continue
            d = res.setdefault(tag, {}).setdefault(b, dict(heads=0, code=0, row=0, col=0, recon=0)); d['heads'] += R
            d['code'] += int((z[:, h] != zz[:, h]).sum()); d['row'] += int((rfull[:, h] != rf[:, h]).sum()); d['col'] += int((c[:, h, 0] != cc[:, h]).sum()); d['recon'] += int((o[:, h] != dec[:, h]).sum())
json.dump(res, open(sys.argv[2], 'w'), indent=1); print(json.dumps(res))

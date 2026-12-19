"""E-0169 p1 non-verdict gate (definitions in GATE_FROZEN.md). usage: gate169.py out.json [T] [layers]"""
import sys, json, time, torch
import ref169base as RF
import carry169 as CY
dev = 'cuda'
out = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 512
LAY = list(range(24)) if len(sys.argv) <= 3 or sys.argv[3] == 'all' else [int(x) for x in sys.argv[3].split(',')]
CK = [63, 127, 255, 511]
C = torch.load(__import__('os').environ.get('E169_CAP', '/SSD/actquant_rloop/E-0159/cap/cap_a.pt'), map_location='cpu'); plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']
R_ = len(C['layers']); res = {m: dict(LEW=0., TIE=0., Wen=0., Wz=0., Wn=0., err={t: [0., 0.] for t in CK}, sigma=0., Ren=0.) for m in ('db7', 'carry', 'ctrl')}
per_layer = {}; t0 = time.time()
for j in LAY:
    bits = torch.as_tensor(plan[j][0]).to(dev).int(); w = plan[j][1].to(dev).float(); H = bits.numel()
    lay = [C['layers'][r][j] for r in range(R_)]
    A_log = lay[0]['A_log'].to(dev); dtb = lay[0]['dt_bias'].to(dev)
    S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().contiguous(); K = V = 128
    st_ = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    qa, ka, va, aa, ba = st_('q'), st_('k'), st_('v'), st_('a').reshape(T, R_, H), st_('b').reshape(T, R_, H)
    gg = (-A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dtb.float())).contiguous(); bb = ba.float().sigmoid().contiguous()
    S0t = S0.transpose(-1, -2).contiguous(); qm = bits < 16; m2 = bits == 2; m2e = m2[None, :, None, None]
    dec0 = RF.fit_parts(S0t, bits, w)[0]
    O0 = torch.where(qm[None, :, None, None], dec0, S0t.half().float())
    m = R_
    for mode in ('db7', 'carry', 'ctrl'):
        O = O0.clone(); Cu = torch.zeros(m, H, K, device=dev); Csv = torch.zeros(m, H, V, device=dev)
        Pq = torch.zeros(m, 8, H, K, device=dev); Vq = torch.zeros(m, 8, H, V, device=dev); Sx = S0t.clone()
        gen = torch.Generator(device=dev); gen.manual_seed(169000 + j)
        a_ = res[mode]; lew = tie = wen = wz = wn = 0.
        for t in range(T):
            o = CY.step(O, Cu, Csv, Pq, Vq, qa[t], ka[t], va[t], gg[t], bb[t], bits, w, mode=mode, gen=gen)
            U, X1 = o['Om'], o['On']
            if mode == 'db7': Cn = torch.zeros_like(U)
            else: Cn = o['Cu'][..., None] * o['Csv'][..., None, :]
            Pi = (X1 + Cn - U)
            W = o['Rr'][0][0][..., None] * Vq[:, 0][..., None, :]
            zz_nw = RF.fit_parts(o['AO'], bits, w)[3]
            Z = (zz_nw == o['zz']) & m2e
            Pi2 = Pi ** 2 * m2e
            lew += float((Pi2 * Z).sum()); tie += float(Pi2.sum()); wen += float(((W ** 2) * m2e).sum()); wz += float(((W ** 2) * Z).sum()); wn += float(((W != 0) & m2e).sum())
            # exact state
            qf, kf = RF.norm_qk(qa[t], ka[t], K, H); bk = bb[t][..., None] * kf
            Sx = RF._A(Sx, kf, bb[t], gg[t].exp()) + bk[..., None] * va[t].float()[..., None, :]
            O, Cu, Csv, Pq, Vq = X1, o.get('Cu', Cu), o.get('Csv', Csv), o['Pn'] if 'Pn' in o else Pq, o['Vn'] if 'Vn' in o else Vq
            if t in CK:
                Lg = O + (Cu[..., None] * Csv[..., None, :] if mode != 'db7' else 0.) + torch.einsum('nmhk,nmhv->nhkv', Pq, Vq)
                e = ((Lg - Sx) ** 2 * m2e).sum(); n = (Sx ** 2 * m2e).sum()
                a_['err'][t][0] += float(e); a_['err'][t][1] += float(n)
        a_['LEW'] += lew; a_['TIE'] += tie; a_['Wen'] += wen; a_['Wz'] += wz; a_['Wn'] += wn
        per_layer.setdefault(j, {})[mode] = dict(LEW=lew, TIE=tie, Wen=wen, Wz=wz)
    print('layer', j, {m: round(res[m]['LEW'], 3) for m in res}, round(time.time() - t0), 's', flush=True)
    json.dump(dict(T=T, layers=LAY, res=res, per_layer=per_layer), open(out, 'w'), indent=1)
d = res['db7']
print('RESULT reduction carry', 1 - res['carry']['LEW'] / d['LEW'], 'ctrl', 1 - res['ctrl']['LEW'] / d['LEW'])
json.dump(dict(T=T, layers=LAY, res=res, per_layer=per_layer, reduction_carry=1 - res['carry']['LEW'] / d['LEW'], reduction_ctrl=1 - res['ctrl']['LEW'] / d['LEW']), open(out, 'w'), indent=1)

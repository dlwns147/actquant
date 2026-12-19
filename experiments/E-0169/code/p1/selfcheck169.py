"""reference-vs-self: carry169.step(mode='db7') == ref163.step bitwise (On, o, queue) over T steps, layers given; and carry mode: non-width-2 heads equal db7 mode of the same chain? (heads of width !=2 see C=0 but chains diverge only via nothing: they must be bit-equal to the db7 chain)."""
import sys, torch
import ref169base as RF, carry169 as CY
dev = 'cuda'; T = 96
C = torch.load('/SSD/actquant_rloop/E-0159/cap/cap_a.pt', map_location='cpu'); plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']
bad = 0; badn = 0
for j in [int(x) for x in sys.argv[1].split(',')]:
    bits = torch.as_tensor(plan[j][0]).to(dev).int(); w = plan[j][1].to(dev).float(); H = 32
    lay = [C['layers'][r][j] for r in range(4)]
    st_ = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    qa, ka, va, aa, ba = st_('q'), st_('k'), st_('v'), st_('a').reshape(T, 4, H), st_('b').reshape(T, 4, H)
    gg = (-lay[0]['A_log'].to(dev).exp() * torch.nn.functional.softplus(aa.float() + lay[0]['dt_bias'].to(dev))); bb = ba.float().sigmoid()
    S0t = torch.stack([x['S0'] for x in lay]).to(dev).float().transpose(-1, -2).contiguous()
    qm = bits < 16
    O0 = torch.where(qm[None, :, None, None], RF.fit_parts(S0t, bits, w)[0], S0t.half().float())
    Oa = O0.clone(); Ob = O0.clone(); Oc = O0.clone()
    Pa = torch.zeros(4, 8, H, 128, device=dev); Va = torch.zeros_like(Pa); Pb, Vb = Pa.clone(), Va.clone(); Pc, Vc = Pa.clone(), Va.clone()
    Cu = torch.zeros(4, H, 128, device=dev); Cs = torch.zeros_like(Cu); live = (bits < 16).float()[None, :, None]
    for t in range(T):
        r = RF.step(Oa, Pa, Va, qa[t], ka[t], va[t], gg[t], bb[t], bits, w)
        Pa = torch.stack([r['Rr'][i + 1][0] for i in range(7)] + [r['pc'][0] * live], 1); Va = torch.cat([Va[:, 1:], (r['vc'][0] * live)[:, None]], 1); Oa = r['On']
        s = CY.step(Ob, Cu * 0, Cs * 0, Pb, Vb, qa[t], ka[t], va[t], gg[t], bb[t], bits, w, mode='db7'); Pb, Vb, Ob = s['Pn'], s['Vn'], s['On']
        c = CY.step(Oc, Cu, Cs, Pc, Vc, qa[t], ka[t], va[t], gg[t], bb[t], bits, w, mode='carry', gen=None) if False else None
        bad += int((Oa != Ob).sum() + (Pa != Pb).sum() + (Va != Vb).sum() + (r['o'] != s['o']).sum())
    print('layer', j, 'db7-mode vs ref163.step unequal values so far', bad, flush=True)
# carry mode: non-width-2 heads bitwise equal to db7 chain
for j in [int(x) for x in sys.argv[1].split(',')][:2]:
    bits = torch.as_tensor(plan[j][0]).to(dev).int(); w = plan[j][1].to(dev).float(); H = 32
    lay = [C['layers'][r][j] for r in range(4)]
    st_ = lambda n: torch.stack([x[n][:T] for x in lay], 1).to(dev)
    qa, ka, va, aa, ba = st_('q'), st_('k'), st_('v'), st_('a').reshape(T, 4, H), st_('b').reshape(T, 4, H)
    gg = (-lay[0]['A_log'].to(dev).exp() * torch.nn.functional.softplus(aa.float() + lay[0]['dt_bias'].to(dev))); bb = ba.float().sigmoid()
    S0t = torch.stack([x['S0'] for x in lay]).to(dev).float().transpose(-1, -2).contiguous(); qm = bits < 16
    O0 = torch.where(qm[None, :, None, None], RF.fit_parts(S0t, bits, w)[0], S0t.half().float()); n2 = (bits != 2)
    st = {}
    for mode in ('db7', 'carry'):
        O = O0.clone(); P = torch.zeros(4, 8, H, 128, device=dev); V_ = torch.zeros_like(P); Cu = torch.zeros(4, H, 128, device=dev); Cs = torch.zeros_like(Cu)
        for t in range(T):
            s = CY.step(O, Cu, Cs, P, V_, qa[t], ka[t], va[t], gg[t], bb[t], bits, w, mode=mode)
            O, P, V_ = s['On'], s['Pn'], s['Vn']; Cu, Cs = s.get('Cu', Cu), s.get('Csv', Cs)
        st[mode] = (O, P, V_)
    badn += int((st['db7'][0][:, n2] != st['carry'][0][:, n2]).sum() + (st['db7'][1][:, :, n2] != st['carry'][1][:, :, n2]).sum())
    print('layer', j, 'carry-mode non-width-2 heads vs db7 mode unequal', badn)
print('SELFCHECK db7-vs-ref163', bad, 'carry-nonwidth2-vs-db7', badn)

"""state180.py (step 180): the switch. on(): the four calls of a coded write (cmp191k.m0, gdn126s.step(chk=True, msel=1), cmp191k.comp, gdn190r.step: state158.py, state159b.py, sw194.py, cmp191.py all make them through the modules) are collected and launched together as kern180's two kernels a width class.
Every other launch (fp32 phase msel = 0, writes without correction, a gate per row instead of per head) goes to the old kernels. E180_FUSE=1 with go180.py in front of any driver: go180.py refill179k.py --base .. (the driver's own file is not touched)"""
import os, sys, torch
import gdn126s as GS, cmp191k as K9, gdn190r as G9, d170, kern180 as Q
O = {}; P = {}; SC = {}; N = dict(fused=0, old=0)


def scratch(m, H, dev):
    k = (m, H, str(dev))
    if k not in SC: SC[k] = torch.zeros(m, H, 11, 128, device=dev)      # made in the first, eager step, as cmp191.BUF['Y']; the graph uses the same memory
    return SC[k]


def m0(L, d, Y, mode, tt, ly, dm, K=128, V=128):
    assert not P, 'a write was begun and not ended'
    if mode.dim() != 2: N['old'] += 1; return O['m0'](L, d, Y, mode, tt, ly, dm, K, V)
    P.update(L=L, d=d, Y=Y, mode=mode, tt=tt, ly=int(ly), dm=dm)


def step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, **k):
    if not P: return O['step'](qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, **k)
    assert k.get('msel') == 1 and k.get('chk') and L is P['L'] and d['codes'] is P['d']['codes'] and cls is L.xcls and k.get('qsh', 1) == 1 and k.get('only') is None and k.get('dm', 0) == P['dm'] and (not k.get('dm') or k['tt'] is P['tt'] and k['ly'] == P['ly']) and m == P['mode'].shape[0] and Hh == L.H and DK == DV == 128, 'not the launch that follows m0'
    P.update(inp=(qc, kc, vc, gc, bc), o=o, per=k['per'], l2=l2, Hk=Hk, M=MM, dq=d); return o


def comp(L, d, X, Y, kc, gc, bc, co, cs, mode, tt, kap, tau, ly, dm, l2, Hk, K=128, V=128):
    if not P: return O['comp'](L, d, X, Y, kc, gc, bc, co, cs, mode, tt, kap, tau, ly, dm, l2, Hk, K, V)
    assert 'inp' in P and L is P['L'] and mode is P['mode'] and kc is P['inp'][1]; P.update(co=co, cs=cs, kap=kap, tau=tau)


def rsr(L, d, X, mode, tt, ut, st, lam, ly, dm, K=128, V=128):
    if not P: return O['rsr'](L, d, X, mode, tt, ut, st, lam, ly, dm, K, V)
    p = dict(P); P.clear(); assert 'co' in p and L is p['L'] and mode is p['mode'] and int(ly) == p['ly']; N['fused'] += 1
    for f, g, a, k in Q.launches(L, p['dq'], p['inp'], p['o'], scratch(mode.shape[0], L.H, mode.device), p['Y'], mode, tt, ly, p['co'], p['cs'], p['kap'], p['tau'], ut, st, lam, dm, p['per'], p['l2'], p['Hk'], p['M'], int(ly) == d170.NLAY[0] - 1): f[g](*a, **k)


def on():
    if O: return
    O.update(m0=K9.m0, step=GS.step, comp=K9.comp, rsr=G9.step); K9.m0, GS.step, K9.comp, G9.step = m0, step, comp, rsr


def off():
    if O: K9.m0, GS.step, K9.comp, G9.step = O['m0'], O['step'], O['comp'], O['rsr']; O.clear(); P.clear()

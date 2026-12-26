"""E-0572 driver = actquant br190 (7 MB state, RSR), KV width chosen per row, role and span. Arena container 8 bit; every write into it first goes through the engine's own codec (qpack / qunpack, 128 groups)
at the wanted width: a 2-bit grid is exact in 8 bit (255 / 3 = 85), a 3-bit one off by at most half of 1/255 of the range. Row meta['kv'] = [[start, wK, wV], ..]: a 128-block uses the last entry whose start <= its first position.
usage as br190; env E572_NATIVE=2|3: the engine's own path at that width, meta['kv'] ignored."""
import os, sys, json
X = '/SSD/actquant_rloop/work/rloop/experiments/E-0190'; sys.path[:0] = [X + '/code', X + '/codeq']
import torch
if 'A6000' in torch.cuda.get_device_name() and 'Ada' not in torch.cuda.get_device_name(): sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import a6; a6.install()
FP16 = os.environ.get('E572_STATE') == 'fp16'      # exact state (kind 'F' rows, rounded to half after every write), as actquant's brj190 fp16 arm: only the KV is quantized
if FP16: import br184b as BR
else: import br190 as BR
import engine98i as EI, engine98f as EF, packed98 as P, engine93hq as Q
sys.path.append(os.path.dirname(os.path.abspath(__file__))); import kvarn; PRE = {}      # step 16
NAT = os.environ.get('E572_NATIVE'); b0 = EI.build; ROWS = json.load(open(sys.argv[sys.argv.index('--spec') + 1]))['rows']; KV = {r: x['meta'] for r, x in enumerate(ROWS) if 'kv' in x['meta']}; N = {}; DON = {}; put0 = P.ArenaLayer.put; assert P.G == 128, P.G
for r, m in KV.items():      # S2 = recurrent state of the 2-bit replay, whole attention cache (stored blocks and exact window) taken from the A3 row of the same text at P (partner p2)
    if m.get('arm') == 'S2': m.pop('kv2', None); DON[r] = next(q for q, z in KV.items() if z['arm'] == 'A3' and z['item'] == m['item'])


ATT = []
def spans(r, li):
    """width table of row r in layer li: [[start, wK, wV], ..]; meta['kvl'] = one table per attention layer (allocation over layers)"""
    m = KV[r]
    if 'pmk' in m: w = PQ[r]['w'][ATT.index(li)] if r in PQ else 16; return [[0, 16, 16], [128, w, w]]
    return m['kvl'][ATT.index(li)] if 'kvl' in m else m['kv']


def fq(X, role, w):
    if w >= 16: return X
    t = (X.transpose(1, 2) if role == 'K' else X).contiguous(); y = Q.qunpack(*Q.qpack(t, w), w); return (y.transpose(1, 2) if role == 'K' else y).contiguous().to(X.dtype)


ST = {}
def cod(X, role, w, gain):
    """codec values; gain = the SAME codes, spread about their group mean rescaled by least squares to the true values (one number a group, stored in the scale: no extra byte). Slope and error statistics by role, layer, width."""
    y = fq(X, role, w)
    if w >= 16: return y
    ax = 1 if role == 'K' else 2; x, z = X.float(), y.float(); g = lambda t: t.reshape(t.shape[0], -1, 128, t.shape[2]) if role == 'K' else t.reshape(t.shape[0], t.shape[1], -1, 128); x, z = g(x), g(z); d = 2 if role == 'K' else 3
    xm, zm = x.mean(d, keepdim=True), z.mean(d, keepdim=True); a, b = x - xm, z - zm; xz, zz, xx = ((u * v).sum(d, keepdim=True) for u, v in ((a, b), (b, b), (a, a)))
    if gain:      # 1 least squares gl; 2 energy restored ge = sqrt(xx / zz); 3 its mirror 2 gl - ge (same squared error as 2, less spread)
        gl = xz / zz.clamp_min(1e-12); ge = (xx / zz.clamp_min(1e-12)).sqrt(); z = zm + b * {1: gl, 2: ge, 3: 2 * gl - ge}[int(gain)]; y = z.reshape(X.shape).to(X.dtype); b = z - z.mean(d, keepdim=True)
    k = (role, w, gain); q = ST.setdefault(k, torch.zeros(4, device=X.device, dtype=torch.float64)); q += torch.stack([(a * b).sum(), (b * b).sum(), (a * a).sum(), ((x - z) ** 2).sum()]).double(); return y


SELF = {}; VG = [None]; CUR = [None]; MU = {}; SG = {}; TAB = {}      # MU[layer]: per row sum over blocks of the block mean of the 2-bit value error, of the raw values' block mean, count, sum of squares of the first
def verr(X, mode):      # meta np = 1 (step 33): the first block is left exact, as in the 2-bit arms
    """what is wrong with a 2-bit VALUE: X [nkv, n, D] raw. e = codec error at 2 bit; per block of 128 tokens and channel its mean over the tokens is the part that does not average out when attention spreads over the block.
    noise = Gaussian of the same energy per token and 128 channels, unrelated to the content | common = only that mean | rest = e without it | roll = e of the next token of the block (same size, same common part, wrong token)"""
    x = X.float(); e = fq(X, 'V', 2).float() - x; b = e.unflatten(1, (-1, 128)); mu = b.mean(2, keepdim=True)
    if CUR[0] is not None:
        li, r = CUR[0]; m_ = mu.squeeze(2); xm = x.unflatten(1, (-1, 128)).mean(2); q = MU.setdefault(li, dict(e=torch.zeros(len(ROWS), m_.shape[0] * m_.shape[2], device=x.device), x=torch.zeros(len(ROWS), m_.shape[0] * m_.shape[2], device=x.device), n=torch.zeros(len(ROWS)), s=torch.zeros(len(ROWS), device=x.device))); q['e'][r] += m_.sum(1).flatten(); q['x'][r] += xm.sum(1).flatten(); q['n'][r] += m_.shape[1]; q['s'][r] += m_.pow(2).sum()
    if mode == 'noise':
        if VG[0] is None: VG[0] = torch.Generator(device=X.device).manual_seed(572)
        g = torch.randn(e.shape, device=e.device, generator=VG[0]).unflatten(2, (-1, 128)); q = e.unflatten(2, (-1, 128)); o = (g * (q.pow(2).sum(-1, keepdim=True) / g.pow(2).sum(-1, keepdim=True)).sqrt()).flatten(2) * KV[CUR[0][1]].get('ns', 1.)      # step 11: amplitude scale
    elif mode == 'flip':      # the common part with the sign of each channel drawn at random, one draw a layer for all blocks and texts: same size, as coherent over tokens and blocks, wrong direction
        li = CUR[0][0]; sg = SG.setdefault(li, (torch.randint(0, 2, (b.shape[0], 1, 1, b.shape[3]), generator=torch.Generator().manual_seed(5720 + li)) * 2 - 1).to(b)); o = (mu * sg).expand_as(b).flatten(1, 2)
    elif mode in ('tab31', 'untab', 'detab'):      # step 2h: one constant a channel (block-mean error averaged over 163 other texts, specs/tab.npz). tab31 = clean values + the constant, last attention layer only | untab = common part without the constant | detab = 2-bit error without the constant
        if not TAB: import numpy as np; TAB.update({int(k): torch.from_numpy(v).to(x) for k, v in np.load(os.path.dirname(os.path.abspath(__file__)) + '/../specs/tab.npz').items()})
        li = CUR[0][0]; c = TAB[li].view(b.shape[0], 1, 1, b.shape[3]).expand_as(b); o = (c * (li == max(TAB)) if mode == 'tab31' else mu.expand_as(b) - c if mode == 'untab' else b - c).flatten(1, 2)
    else: o = {'common': mu.expand_as(b), 'rest': b - mu, 'roll': b.roll(1, 2)}[mode].flatten(1, 2)
    k = ('V', mode, 0); q = ST.setdefault(k, torch.zeros(4, device=X.device, dtype=torch.float64)); q += torch.stack([((x + o) * x).sum(), (x + o).pow(2).sum(), x.pow(2).sum(), o.pow(2).sum()]).double(); return (x + o).to(X.dtype)


FS = {}; TKN = {}
def flip0(X, role, m, r, li):
    """step 23a: KVarN keys; values V + s_b e_b with KVarN's own error e and a sign s_b a block: 'ind' independent signs, 'neg' -1 everywhere (the mirror: every block's error, and every product between blocks, keeps its size); 'pat' = KVarN keys with values under a random pattern a block (KF's values)"""
    y = kvarn.codec(X, role)
    if role == 'K': return y
    if m == 'pat': return kvarn.signed(X, role)
    if m == 'cen': x = X.float().unflatten(1, (-1, 128)); mu = x.mean(2, keepdim=True); return (kvarn.codec((x - mu).flatten(1, 2), role).float().unflatten(1, (-1, 128)) + mu).flatten(1, 2).to(X.dtype)      # step 25: values rounded after taking out the block mean (kept exact)
    if m == 'neg31' and li != 31: return y
    if m == 'neg31': m = 'neg'      # step 25: the mirror in the last attention layer only
    if m == 'neg': s = -1.
    else:
        if r not in FS: FS[r] = torch.Generator(device=X.device).manual_seed(9100 + r)
        s = (torch.randint(0, 2, (1, X.shape[1] // 128, 1, 1), generator=FS[r], device=X.device) * 2 - 1).float().expand(-1, -1, 128, 1).reshape(1, -1, 1)
    return (X.float() + s * (y.float() - X.float())).to(X.dtype)


KEEP = {}; FE = {}; CORR = {}; PAIR = {}
SGN = {}
def fresh0(X, role, tag='write', key=None, keys=None):
    if keys and os.environ.get('E573_CHECK'): [SGN.__setitem__(k, SGN.get(k, 0) + 1) for k in keys]
    y = kvarn.signed(X, role, key=key, keys=keys); q = FE.setdefault((role, tag), torch.zeros(2, device=X.device, dtype=torch.float64)); q += torch.stack([((y.float() - X.float()) ** 2).sum(), (X.float() ** 2).sum()]).double(); return y


def fresh(sl, r, t, d0, pos):
    """step 18, meta fresh = 1: raw values of all stored blocks are kept on the card; each time the row stores a block, every block after the first is encoded again with new sign patterns"""
    for q in [q for q in KEEP if sl.items[q] is None]: KEEP.pop(q)
    for i in ATT:
        Ly = sl.cache.layers[i]; T = sl.rows[r][i][0][sl.rows[r][i][2]][2]
        for role, nm in (('K', 'wk'), ('V', 'wv')):
            L = KEEP[r][Ly.li, role]; assert sum(x.shape[1] for x in L) == t, ('raw blocks missing', r, i, t, [x.shape for x in L][:3])
            if t > 128 and os.environ.get('E572_CORR'):      # partner p15: how much of the error is the same in two independent draws (tokens; and their 128-token block means)
                X = torch.cat(L, 1)[:, 128:].float(); e1, e2 = (kvarn.signed(X, role).float() - X for _ in range(2)); m = lambda e: e.unflatten(1, (-1, 128)).mean(2)
                for g, (u, v) in dict(token=(e1, e2), block=(m(e1), m(e2))).items(): q = CORR.setdefault((role, g), torch.zeros(2, device=X.device, dtype=torch.float64)); q += torch.stack([(u * v).sum(), ((u * u).sum() + (v * v).sum()) / 2]).double()
            if t > 384 and os.environ.get('E572_CORR'):      # step 19: how alike the block-mean errors of DIFFERENT blocks are (0 independent, 1 the same), by codec
                for g, Y in dict(fixed=kvarn.codec(X.to(L[0].dtype), role), shared=kvarn.signed(X.to(L[0].dtype), role, key=(KV[r]['unit'], Ly.li, role)), perblock=kvarn.signed(X.to(L[0].dtype), role)).items():
                    e = m(Y.float() - X).double(); own = (e * e).sum(); B = e.shape[1]; q = PAIR.setdefault((role, g), torch.zeros(4, device=X.device, dtype=torch.float64)); q += torch.stack([(e.sum(1) ** 2).sum() - own, (B - 1) * own, ((Y.float() - X) ** 2).sum().double(), (X ** 2).sum().double()])
            if t > 128: X = torch.cat(L, 1)[:, 128:]; put0(Ly, r, role, 8, T, torch.cat([fresh0(X[:, a:a + 8192], role, 'again') for a in range(0, X.shape[1], 8192)], 1), 128)


RAW = {}; CNT = {}; END = {}; AGE = {}; AGED = {}
def put(s, r, role, w, T, X, o, S=None):
    assert w == 8 and o % 128 == 0 and X.shape[1] % 128 == 0, (w, o, X.shape); Y = []
    if S is None:
        CNT[r] = CNT.get(r, 0) + X.shape[1] // 128
        if 'pmk' in KV[r]: PQ.setdefault(r, dict(w=[16] * len(ATT), log=[], peak=0))
        S = spans(r, s.li)
        if KV[r].get('fresh'): L_ = KEEP.setdefault(r, {}).setdefault((s.li, role), []); assert o == sum(x.shape[1] for x in L_), (r, o); L_.append(X.clone())
        if KV[r].get('age'): AGE.setdefault(r, {}).setdefault((s.li, role), []).extend((o + i, X[:, i:i + 128].clone()) for i in range(0, X.shape[1], 128))
        if KV[r].get('kv2') and o < KV[r]['L'] + KV[r]['P']: RAW.setdefault(r, {}).setdefault((s.li, role), []).append((o, X.cpu())); pass
    a = 0; CUR[0] = (s.li, r)
    while a < X.shape[1]:
        f = lambda p: [z for z in S if z[0] <= p][-1][1 + (role == 'V')]; w0 = f(o + a); b = a + 128
        while b < X.shape[1] and f(o + b) == w0: b += 128
        Y.append((PRE[s.li, role][:, a:b] if (s.li, role) in PRE else kvarn.codec(X[:, a:b], role)) if KV[r].get('codec') == 'kvarn' and w0 == 2 else flip0(X[:, a:b], role, KV[r]['flip'], r, s.li) if KV[r].get('codec') == 'flip' and w0 == 2 else fresh0(X[:, a:b], role, keys=[(KV[r]['unit'], KV[r]['seed_no'], s.li, role, o + q_) for q_ in range(a, b, 128)]) if KV[r].get('codec') == 'signed' and w0 == 2 else (kvarn.feedback(X[:, a:b]) if role == 'V' else kvarn.codec(X[:, a:b], role)) if KV[r].get('codec') == 'ef' and w0 == 2 else fresh0(X[:, a:b], role, 'shared', (KV[r]['unit'], s.li, role)) if KV[r].get('codec') == 'shared' and w0 == 2 else torch.cat([X[:, a:b][:, :max(0, 128 - o - a)], verr(X[:, a:b][:, max(0, 128 - o - a):], KV[r]['verr'])], 1) if role == 'V' and KV[r].get('verr') and KV[r].get('np') and b + o > 128 else X[:, a:b] if role == 'V' and KV[r].get('verr') and KV[r].get('np') else verr(X[:, a:b], KV[r]['verr']) if role == 'V' and KV[r].get('verr') else cod(X[:, a:b], role, w0, KV[r].get('gain', 0) if w0 == 2 else 0)); N[role, w0] = N.get((role, w0), 0) + (b - a) // 128; a = b
    Y = torch.cat(Y, 1)
    if KV[r].get('tab') and role == 'V' and s.li == 31:      # step 24: the constant mean error of KVarN in the last attention layer taken out of every 2-bit block
        if 't' not in TKN: import numpy as np; TKN['t'] = torch.tensor(np.load(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/specs/tabkn.npz')['KVarN'], device=X.device)[:, None]; s_ = torch.tensor(np.load(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/specs/tabkn.npz')['KS'], device=X.device)[:, None]; TKN['s'] = s_ * TKN['t'].norm() / s_.norm(); print('[drv] step 24 table', tuple(TKN['t'].shape), flush=True)
        k = max(0, 128 - o); D_ = KV[r]['tab'] * TKN['t'] - (TKN['s'] if KV[r].get('swap') else 0)      # step 25: dose (1 = offset out, 2 = reversed); swap = KS's offset of the same norm in its place
        if Y.shape[1] > k:
            e0 = (Y[:, k:].float() - X[:, k:].float()); Y = torch.cat([Y[:, :k], (Y[:, k:].float() - D_).to(Y.dtype)], 1); e1 = (Y[:, k:].float() - X[:, k:].float()); q = TKN.setdefault('q', {}).setdefault((float(KV[r]['tab']), KV[r].get('swap', 0)), torch.zeros(4, device=X.device, dtype=torch.float64)); q += torch.stack([(e0.mean(1) ** 2).sum(), (e1.mean(1) ** 2).sum(), (e0 ** 2).sum(), (e1 ** 2).sum()]).double()
    if role == 'V' and s.li == 31 and (KV[r].get('stab') or KV[r].get('mk')):      # step 35a: the offset from the text's OWN rounding error: mean over its first stab blocks after the first, then fixed (one vector a text). mk = measure only. Energy of the block means kept, counted from block stab + 1 on (64 for all arms)
        k = max(0, 128 - o); q = SELF.setdefault(r, dict(s=0., n=0, b=None, m=torch.zeros(3, dtype=torch.float64, device=X.device))); M_ = int(KV[r].get('stab') or 0)
        for a in range(k, X.shape[1], 128):
            x_, y_ = X[:, a:a + 128].float(), Y[:, a:a + 128].float(); e_ = (kvarn.codec(X[:, a:a + 128], 'V').float() - x_) if KV[r].get('codec') != 'kvarn' or KV[r].get('tab') else y_ - x_; raw = e_.mean(1)
            if q['b'] is not None: Y[:, a:a + 128] = (y_ - q['b'][:, None]).to(Y.dtype)
            q['s'] = q['s'] + raw; q['n'] += 1
            if M_ and q['n'] == M_: q['b'] = q['s'] / M_
            if q['n'] > 64: f_ = Y[:, a:a + 128].float().mean(1) - x_.mean(1); q['m'] += torch.stack([(raw ** 2).sum(), (f_ ** 2).sum(), torch.ones((), device=X.device)]).double()
    if 'jb' in sys.modules: sys.modules['jb'].stored(r, s.li, role, o, X, Y, KV[r], kvarn.codec)      # step 30
    put0(s, r, role, w, T, Y, o)


def pack(eng, sl):
    """row by row through put(); replaces the engine's batched flush (pack126), which writes the arena without ArenaLayer.put"""
    W = EF.W
    for r, it in enumerate(sl.items):
        if it is None: continue
        t = eng._target(int(sl.lens[r])); d0 = sl.done.get(r, 0)
        if t <= d0: continue
        pos = torch.arange(d0, t, device=eng.dev) % W
        PRE.clear()
        if KV[r].get('codec') == 'kvarn':      # the eight layers in one call (same numbers, an eighth of the kernel launches)
            for role, nm in (('K', 'wk'), ('V', 'wv')): Z = [getattr(sl.cache.layers[i], nm)[r][:, pos] for i in eng.att]; y = kvarn.codec(torch.cat(Z), role).split([z.shape[0] for z in Z]); PRE.update({(sl.cache.layers[i].li, role): y[j] for j, i in enumerate(eng.att)})
        for i in eng.att: Ly = sl.cache.layers[i]; st, un, cur = sl.rows[r][i]; assert not un and st[cur][:2] == (8, 8), st; T = st[cur][2]; put(Ly, r, 'K', 8, T, Ly.wk[r][:, pos], d0); put(Ly, r, 'V', 8, T, Ly.wv[r][:, pos], d0)
        if KV[r].get('fresh'): fresh(sl, r, t, d0, pos)
        PRE.clear(); sl.done[r] = t; END[r] = t; age(sl, r, t); demote(sl, r, t)


CHK = {}; SLP = {}; FMT = []; ORG = {}; WH = {}; LV = {}; BB = {16: 32768 * 128, 4: 8704 * 128, 3: 6656 * 128, 2: 4675 * 128}      # bytes of a 128-token block, K + V of 8 layers, side data counted (2 bit: KVarN's 2.31 / 2.25)
def merge3(x, role):
    """x holds 4-bit values, 16 levels a group of 128 between its min and max: neighbouring levels are merged to their middle = 8 levels, the 3-bit format as it is. A new min / max rounding of the same 16 levels pushes them outward (slope 1.06)"""
    t = (x.transpose(1, 2) if role == 'K' else x).float(); g = t.reshape(*t.shape[:-1], -1, 128); lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True); s = ((hi - lo) / 15).clamp_min(1e-10)
    y = (((g - lo) / s).round().clamp(0, 15).div(2, rounding_mode='floor') * 2 + .5) * s + lo; y = y.reshape(t.shape); return (y.transpose(1, 2) if role == 'K' else y).contiguous().to(x.dtype)


def slope1(x, role):
    """KVarN of the stored values, the spread of each of its rows (K: channel, V: token) rescaled so that its slope on what was stored is 1; the factor goes into the row scale, no byte"""
    y = kvarn.codec(x, role).float(); u = x.float(); d = 1 if role == 'K' else 2; um, ym = u.mean(d, keepdim=True), y.mean(d, keepdim=True); a, b = u - um, y - ym; ab = (a * b).sum(d, keepdim=True); aa = (a * a).sum(d, keepdim=True)
    return (ym + b * torch.where(ab > 0, aa / ab.clamp_min(1e-12), torch.ones_like(ab)).clamp(.5, 2.)).to(x.dtype)


UB = {16: (262144, 262144), 4: (69632, 69632), 3: (53248, 53248), 2: (37888, 36864)}      # bytes of one layer's K, V for a 128-token block (2 bit: KVarN 2.3125 / 2.25 bit an element)
def plan2(w, fl, bud, order='old'):
    """step 2: w = {block: [width of each unit]}, a unit = (attention layer, K | V), fl = final width of each unit. While over the budget one block goes down a step in all its units that may still go down: 4 -> 3 for all blocks first, then 3 -> 2. Returns [(block, unit, new width)] in order and the bytes left"""
    cost = lambda x: sum(UB[b][u % 2] for u, b in enumerate(x)); tot = sum(cost(x) for x in w.values()); J = []
    can = {lv: [u for u, f in enumerate(fl) if f < lv] for lv in (4, 3)}
    while tot > bud:
        for lv in (4, 3):
            c = [o for o, x in w.items() if any(x[u] == lv for u in can[lv])]
            if c: break
        assert c, ('over the KV budget with every unit at its final width', tot, bud)
        o = min(c) if order == 'old' else max(c)
        for u in can[lv]:
            if w[o][u] == lv: tot += UB[lv - 1][u % 2] - UB[lv][u % 2]; w[o][u] = lv - 1; J.append((o, u, lv - 1))
    return J, tot


def slope1f(x, role):
    """slope1 written inside the KVarN format: only the row scale and the row offset change, y = (q s' + b') c (partner p3); D2 = its distance from slope1, share of the energy"""
    h, n, D = x.shape; t = x.float().reshape(-1, 128, D); t = t.transpose(1, 2) if role == 'K' else t; b, sc, sr = kvarn.varn(t); lo, hi = b.amin(2, keepdim=True), b.amax(2, keepdim=True)
    s = ((hi - lo) / 3).clamp_min(1e-10); q = ((b - lo) / s).round().clamp(0, 3); f = lambda z: z.half().float(); c = f(sc); u = q * (s * sr) + lo * sr; m = u.mean(2, keepdim=True); ct = lambda z: z - z.mean(2, keepdim=True); T = ct(t); g = lambda z: (ct(z) * T).sum(2, keepdim=True)
    a = ((g(t) - g(m * c)) / g((u - m) * c).clamp_min(1e-10)).clamp(.5, 2.); y = (q * f(a * s * sr) + f(a * lo * sr + (1 - a) * m)) * c; return (y.transpose(1, 2) if role == 'K' else y).reshape(h, n, D).to(x.dtype)


RG = {}
def regain(x, z, p, role, g, flip=False):
    """z about its group mean times the slope of p on x; groups as rounded: K = 128 tokens of a channel, V = g channels of a token"""
    f = lambda t: (t.transpose(1, 2) if role == 'K' else t).float().reshape(x.shape[0], -1, 128 if role == 'K' else g); X, Z, P_ = f(x), f(z), f(p); c = lambda t: t - t.mean(2, keepdim=True); X = c(X); a = (X * c(P_)).sum(2, keepdim=True) / (X * X).sum(2, keepdim=True).clamp_min(1e-12)
    zm = Z.mean(2, keepdim=True)
    if flip: X0 = f(x); k = (((P_ - X0) ** 2).sum(2, keepdim=True) - ((Z - X0) ** 2).sum(2, keepdim=True)).clamp_min(0) / ((Z - zm) ** 2).sum(2, keepdim=True).clamp_min(1e-12); a = 1 + k.sqrt() * (torch.randint(0, 2, Z.shape, device=Z.device, generator=RG.setdefault(str(Z.device), torch.Generator(device=Z.device).manual_seed(573))) * 2 - 1)      # random sign an element, size so that the squared error equals the plain rule's
    y = (zm + (Z - zm) * a).reshape((x.shape[0], x.shape[2], x.shape[1]) if role == 'K' else x.shape); return (y.transpose(1, 2) if role == 'K' else y).contiguous().to(x.dtype)


PQ = {}; PB = {16: 524288, 8: 270336, 4: 139264, 2: 73728}      # bytes of one layer's K + V for a 128-token block, min / max codes with two 16-bit ends a group of 128
def pmkvq(sl, r, t):
    """PM-KVQ (2505.18610) as published: every layer owns a memory = its final width at the horizon; the whole layer is halved in place (16 > 8 > 4 > 2, min / max codes, the ends kept: grids of 255, 15 and 3 steps nest) when its memory is full, never under the final width; new blocks come in at the layer's width.
    meta pmk = {fin: [2 | 4 a layer], nb: blocks at the horizon}. The 16-bit stage sits in the engine's 8-bit container"""
    p = KV[r]['pmk']; q = PQ[r]; n = t // 128 - 1
    for j, i in enumerate(ATT):
        cap = PB[p['fin'][j]] * (p['nb'] - 1)
        while n * PB[q['w'][j]] > cap:
            w = q['w'][j] // 2; assert w >= p['fin'][j], ('over the memory at the final width', r, i, t); q['w'][j] = w; q['log'].append((t, i, w)); Ly = sl.cache.layers[i]; st, un, cur = sl.rows[r][i]; T = st[cur][2]
            for role in 'KV':
                y = Ly.get(r, role, 8, T, t)[:, 128:].clone(); put(Ly, r, role, 8, T, y, 128, [[0, w, w]])
                if os.environ.get('E573_CHECK'): z = Ly.get(r, role, 8, T, t)[:, 128:].float(); y = y.float(); CHK.setdefault((role, w), []).append(float((y - z).pow(2).sum() / y.pow(2).sum())); SLP.setdefault((role, w), []).append(float((y * z).sum() / y.pow(2).sum()))
    q['peak'] = max(q['peak'], 4194304 + sum(n * PB[w] for w in q['w']))


def demote(sl, r, t):
    """meta: bud = bytes of KV allowed, fin = final width [K, V] of each attention layer, order = old | young, rr = minmax | merge. New blocks come in at 4 bit and go down only while the stored blocks are over the budget, from their STORED values; first block exact"""
    m = KV[r]
    if 'pmk' in m: return pmkvq(sl, r, t)
    if not m.get('bud'): return
    fl = [b for x in (m.get('fin') or [[2, 2]] * len(ATT)) for b in x]; q = LV.setdefault(r, dict(w={0: [16] * len(fl)}, peak=0, n=0, log=[])); w = q['w']; [w.__setitem__(o, [4] * len(fl)) for o in range(128, t, 128) if o not in w]
    J, tot = plan2(w, fl, m['bud'], m['order']); q['n'] += len(J); q['peak'] = max(q['peak'], tot)
    if t % 2048 < 128: a = [b for o, x in w.items() if o for b in x]; q['log'].append((t, a.count(4), a.count(3), a.count(2)))
    for u in sorted({u for _, u, _ in J}):
        i = ATT[u // 2]; role = 'KV'[u % 2]; rr = m.get('rrk', m.get('rr')) if role == 'K' else m.get('rr'); Ly = sl.cache.layers[i]; assert Ly.li == i; st, un, cur = sl.rows[r][i]; T = st[cur][2]
        for k3 in (3, 2):
            H_ = [o for o, v, b in J if v == u and b == k3]
            if not H_: continue
            y = Ly.get(r, role, 8, T, t)
            for o in H_:
                x = y[:, o:o + 128].clone()
                if os.environ.get('E573_CHECK') and k3 == 3: ORG[r, i, role, o] = x.clone()      # the stored 4-bit values, for the error of the whole chain
                if rr == 'gain':      # step 1b: the slope-one values with the plain rule's own scale error put back, group by group (sign without the plain rule's extra size)
                    if k3 == 3: x = regain(x, merge3(x, role), fq(x, role, 3), role, 128)
                    else: PRE[Ly.li, role] = regain(x, slope1f(x, role), kvarn.codec(x, role), role, x.shape[2])
                elif rr == 'flip':      # step 1b, arm N: the plain rule's scale error with a random sign for every element: same size, nothing systematic
                    if k3 == 3: x = regain(x, merge3(x, role), fq(x, role, 3), role, 128, True)
                    else: PRE[Ly.li, role] = regain(x, slope1f(x, role), kvarn.codec(x, role), role, x.shape[2], True)
                elif rr == 'signed':      # E-0196: 3 bit = stored levels merged; 2 bit = the static arm's own code (put codes x with signs a block), from the stored values
                    if k3 == 3: x = merge3(x, role)
                    assert m['codec'] == 'signed'
                elif rr == 'merge':
                    if k3 == 3: x = merge3(x, role)
                    else:
                        z = slope1f(x, role); PRE[Ly.li, role] = z
                        if os.environ.get('E573_CHECK'): z0 = slope1(x, role); FMT.append(float((z.float() - z0.float()).pow(2).sum() / x.float().pow(2).sum()))
                w16 = rr == 'flip' and k3 == 3      # not on an 8-level grid: kept as is in the 8-bit container
                put(Ly, r, role, 8, T, x, o, [[0, 16, 16]] if w16 else [[0, k3, k3]]); PRE.pop((Ly.li, role), None)
            if os.environ.get('E573_CHECK'):
                z = Ly.get(r, role, 8, T, t).float(); y = y.float(); k = torch.ones(t, dtype=torch.bool, device=z.device)
                for o in H_: k[o:o + 128] = False; a_, b_ = y[:, o:o + 128], z[:, o:o + 128]; e = float((a_ - b_).pow(2).sum() / a_.pow(2).sum()); CHK.setdefault((role, k3), []).append(e); SLP.setdefault((role, k3), []).append(float((a_ * b_).sum() / a_.pow(2).sum()))
                assert torch.equal(z[:, k], y[:, k]), ('other blocks changed', r, i, role)
                if k3 == 2:
                    for o in H_: a_ = ORG.pop((r, i, role, o)).float(); c_ = lambda t: t - t.mean(1 if role == 'K' else 2, keepdim=True); A_, B_ = c_(a_), c_(z[:, o:o + 128]); WH.setdefault((m.get('rr'), role, i), []).append((float((A_ * B_).sum() / (A_ * A_).sum()), float((z[:, o:o + 128] - a_).pow(2).sum() / (A_ * A_).sum())))


def age(sl, r, t):
    """meta['age'] = N, meta['kvo']: a block whose end is N or more tokens behind the last stored one is written again FROM ITS RAW VALUES at the widths of kvo"""
    if not KV[r].get('age') or r not in AGE: return
    for (li, role), L in AGE[r].items():
        Ly = sl.cache.layers[li]
        while L and L[0][0] + 128 <= t - KV[r]['age']: o, X = L.pop(0); T = sl.rows[r][li][0][sl.rows[r][li][2]][2]; put(Ly, r, role, 8, T, X, o, KV[r]['kvo']); AGED[r] = AGED.get(r, 0) + 1


CK = dict(n=0, bad=0, worst=0.)
def checked(eng, f):
    """smoke only (E572_CHECK=1): after each flush every new block is read back with the ENGINE's own decoder (ArenaLayer.get) and compared with the codec used here on the raw values: equal at native width; within one 8-bit step of the block's range in the 8-bit container"""
    def g(sl):
        W = EF.W; Q0 = {}
        for r, it in enumerate(sl.items):
            if it is None: continue
            t = eng._target(int(sl.lens[r])); d0 = sl.done.get(r, 0)
            if t > d0: pos = torch.arange(d0, t, device=eng.dev) % W; Q0[r] = (d0, t, {(i, a): (Ly.wk if a == 'K' else Ly.wv)[r][:, pos].clone() for i in eng.att for Ly in [sl.cache.layers[i]] for a in 'KV'})
        out = f(sl)
        for r, (d0, t, X) in Q0.items():
            assert sl.done[r] == t, (r, d0, t, sl.done[r])
            for (i, a), x in X.items():
                st, _, cur = sl.rows[r][i]; w = st[cur][a == 'V']; y = sl.cache.layers[i].get(r, a, w, st[cur][2], t)[:, d0:t].float()
                wq = w if NAT else [z for z in spans(r, i) if z[0] <= d0][-1][1 + (a == 'V')]; assert t - d0 == 128 and (not NAT or w == int(NAT)), (t, d0, w)
                if KV[r].get('codec') == 'kvarn':      # partner p14: what the 8-bit container adds, as energy against the codec's own error (2-bit blocks) and against the values (first 128 tokens)
                    q = CK.setdefault('kvarn', {}).setdefault((a, wq), [0., 0., 0.]); z = kvarn.codec(x, a).float() if wq == 2 else x.float(); q[0] += float(((y - z) ** 2).sum()); q[1] += float(((z - x.float()) ** 2).sum()); q[2] += float((x.float() ** 2).sum()); CK['n'] += 1; continue
                z = fq(x, a, wq).float(); ax = 1 if a == 'K' else 2; h = (lambda v, m: getattr(v.unflatten(ax, (-1, 128)), m)(ax + 1, keepdim=True)); tol = 0. if NAT else (h(x.float(), 'amax') - h(x.float(), 'amin')) * (1 / 255 + 1 / 128) + h(x.float().abs(), 'amax') / 128 + 1e-6
                e = (y - z).abs().unflatten(ax, (-1, 128)); CK['n'] += 1; CK['bad'] += int((e > tol).any()); CK['worst'] = max(CK['worst'], float(e.max()))
        return out
    return g


REC = []; RI = []; OPN = []
DOUBT = ('wait', 'hmm', 'alternatively', 'actually')
def smprec(eng, tok):
    """what the SAMPLER gives </think> (temperature 1, top-20, top-p 0.95: engine98t.Sampler), not the full softmax br185 records (partner p3): log p after the cut (-inf = cut away), rank, and the position it is for"""
    import re; V = [tok.convert_tokens_to_string([t]) for t in tok.convert_ids_to_tokens(list(range(len(tok))))]; I_ = torch.tensor([i for i, t in enumerate(V) if t.strip().lower() in DOUBT], device=eng.dev); B_ = torch.tensor([i for i, t in enumerate(V) if t.strip().lower() in ('but', 'however')], device=eng.dev); print('[drv] doubt tokens', len(I_), 'but', len(B_), flush=True)
    st0 = eng.step; TE = 248069
    DOSE = (0., .31, -.31, .2, -.2, .45, -.45) if os.environ.get('E572_DOSE') else (0.,)      # chance that the SAMPLER draws a doubt word (after top-20, top-p 0.95) with its logits shifted by d (partner p5)
    def post(S_, d):
        S2 = S_.clone(); S2[:, I_] += d; tv, ti = torch.topk(S2, 20, -1); p = torch.softmax(tv, -1); asc = p.flip(-1); rem = asc.cumsum(-1) <= 0.05; rem[:, -1] = False; p = torch.where(rem.flip(-1), torch.zeros_like(p), p); return (p * torch.isin(ti, I_)).sum(-1) / p.sum(-1)
    PP = float(os.environ.get('E572_PP') or 0); SEEN = [None]; print('[drv] presence penalty', PP, flush=True)
    BIAS = float(os.environ.get('E572_BIAS') or 0); print('[drv] doubt logit bias', BIAS, flush=True)
    if os.environ.get('E572_OPEN'):      # step 40: per position the token read, full-softmax mass of words that open a re-check (narrow, wide) and that go on to a close, log p the previous position gave this token
        w_ = lambda L: torch.tensor([i for i, t in enumerate(V) if t.strip().lower() in L], device=eng.dev); OA = w_(('wait', 'hmm', 'actually', 'alternatively', 'but', 'however', 'check', 'double', 'verify', 'no')); OB = torch.cat([OA, w_(('let', 'is', 'are', 'what'))]); OC = torch.cat([w_(('so', 'thus', 'therefore', 'hence', 'final', 'answer')), torch.tensor([TE], device=eng.dev)]); LP = [None]; print('[drv] step 40 word sets', len(OA), len(OB), len(OC), flush=True)
        def opn(S_, toks):
            t_ = toks.to(eng.dev).long().reshape(-1)[:S_.shape[0]]; q_ = torch.log_softmax(S_, -1); nl = LP[0].gather(1, t_[:, None])[:, 0] if LP[0] is not None else torch.zeros(len(t_), device=eng.dev); LP[0] = q_; e_ = q_.exp()
            OPN.append(torch.stack([t_.float(), e_[:, OA].sum(-1), e_[:, OB].sum(-1), e_[:, OC].sum(-1), nl.float()], 1).cpu())
    def step(sl, toks, m=None):
        lg = st0(sl, toks, m); S_ = lg.float().reshape(lg.shape[0], -1).clone(); opn(S_, toks) if os.environ.get('E572_OPEN') else None; tv, ti = torch.topk(S_, 20, -1); p = torch.softmax(tv, -1); asc = p.flip(-1); rem = asc.cumsum(-1) <= 0.05; rem[:, -1] = False
        pr = torch.where(rem.flip(-1), torch.zeros_like(p), p); pr = pr / pr.sum(-1, keepdim=True); q = (pr * (ti == TE)).sum(-1); rk = (S_ > S_[:, TE:TE + 1]).sum(-1)
        P_ = torch.softmax(S_, -1); ent = -(P_ * torch.log(P_.clamp_min(1e-30))).sum(-1); REC.append((torch.stack([q.log(), rk.float(), P_[:, I_].sum(-1), P_[:, B_].sum(-1), ent] + [post(S_, d) for d in DOSE], 1).cpu(), [int(x) if sl.items[r] is not None else -1 for r, x in enumerate(sl.lens)]))
        if BIAS: lg.view(lg.shape[0], -1)[:, I_] += BIAS      # step 2e: after the record, before the sampler
        if PP:      # presence penalty as in vLLM: every token this row has generated so far (toks = the last one), prompt not counted
            v_ = lg.reshape(lg.shape[0], -1)
            if SEEN[0] is None: SEEN[0] = torch.zeros(v_.shape, dtype=torch.bool, device=eng.dev); [SEEN[0][r].index_fill_(0, torch.tensor(x['prompt_ids'][x['meta']['pre']:], device=eng.dev), True) for r, x in enumerate(ROWS) if 'pre' in x['meta']]      # step 5: words of the text read in count as generated
            r_ = torch.tensor([r for r, x in enumerate(sl.items) if x is not None], device=eng.dev); SEEN[0][r_, toks.to(eng.dev)[r_]] = True; lg = (v_.float() - PP * SEEN[0]).view(lg.shape); v2 = lg.float().reshape(lg.shape[0], -1); tv, ti = torch.topk(v2, 20, -1); p = torch.softmax(tv, -1); asc = p.flip(-1); rem = asc.cumsum(-1) <= 0.05; rem[:, -1] = False; p = torch.where(rem.flip(-1), torch.zeros_like(p), p); p = p / p.sum(-1, keepdim=True); pe = (p * (ti == TE)).sum(-1)      # third from the end with JS (second without): the sampler's own chance of </think>, after the penalty (partner p13: column 1 is before it)
            REC[-1] = (torch.cat([REC[-1][0], pe[:, None].cpu(), post(v2, 0.)[:, None].cpu()], 1), REC[-1][1])      # last column: the doubt chance after the penalty (partner p8)
        if any('ref' in x['meta'] for x in ROWS):      # step 11a: Jensen-Shannon divergence (nats) of what the sampler draws from (after penalty, top-20, top-p) against the reference row on the same text
            v_ = lg.float().reshape(lg.shape[0], -1); tv, ti = torch.topk(v_, 20, -1); p = torch.softmax(tv, -1); asc = p.flip(-1); rem = asc.cumsum(-1) <= 0.05; rem[:, -1] = False; p = torch.where(rem.flip(-1), torch.zeros_like(p), p); p = p / p.sum(-1, keepdim=True); q = torch.zeros_like(v_).scatter_(1, ti, p)
            if not RI: n_ = {x['rid']: r for r, x in enumerate(ROWS)}; RI.append(torch.tensor([n_.get(x['meta'].get('ref'), r) for r, x in enumerate(ROWS)] + list(range(len(ROWS), v_.shape[0])), device=eng.dev))
            z = q[RI[0]]; mm = (q + z) / 2; kl = lambda u: torch.where(u > 0, u * (u.clamp_min(1e-30) / mm.clamp_min(1e-30)).log(), torch.zeros_like(u)).sum(-1); REC[-1] = (torch.cat([REC[-1][0], ((kl(q) + kl(z)) / 2)[:, None].cpu()], 1), REC[-1][1])
        return lg
    eng.step = step


def prof(eng):
    """E572_PROF=1: where a step's GPU time goes, 12 steps from step 1,500 on, then exit"""
    import torch.profiler as TP, collections, re, time
    st0 = eng.step; k = [0]; pr = [None]; tt = [0]
    def step(sl, toks, m=None):
        k[0] += 1
        if k[0] == 1400: torch.cuda.synchronize(); tt[0] = time.time()
        if k[0] == 1500: torch.cuda.synchronize(); print(f'[prof] {(time.time() - tt[0]) * 10:.1f} ms a step over 100 steps without profiler, rows {sum(x is not None for x in sl.items)} of {len(sl.items)}', flush=True); pr[0] = TP.profile(activities=[TP.ProfilerActivity.CUDA, TP.ProfilerActivity.CPU]); pr[0].__enter__(); tt[0] = time.time()
        r = st0(sl, toks, m)
        if k[0] == 1512:
            torch.cuda.synchronize(); w = (time.time() - tt[0]) * 1000 / 13; pr[0].__exit__(None, None, None); C = collections.Counter(); N_ = collections.Counter(); iv = []
            for e in pr[0].events():
                if str(e.device_type).endswith('CUDA') and not e.is_user_annotation: d = e.time_range.end - e.time_range.start; C[e.name[:90]] += d; N_[e.name[:90]] += 1; iv.append((e.time_range.start, e.time_range.end))
            iv.sort(); busy = 0; end = 0
            for a, b in iv: busy += max(0, b - max(a, end)); end = max(end, b)
            print(f'[prof] wall {w:.1f} ms a step under the profiler, GPU busy {busy / 13000:.1f} ms', flush=True)
            for n, v in C.most_common(30): print(f'[prof] {v / 13000:7.2f} ms a step  x{N_[n] / 13:6.1f}  {n}', flush=True)
            os._exit(0)
        return r
    eng.step = step


def smpsave(out):
    import numpy as np
    if MU: np.savez_compressed(out + '.mu.npz', **{f'{k}_{li}': v.cpu().numpy() for li, q in MU.items() for k, v in q.items()})
    V = torch.stack([a for a, _ in REC]).numpy(); L = np.array([b for _, b in REC]); Z = {}
    for r, x in enumerate(ROWS):
        if r < L.shape[1]: m = L[:, r] >= 0; Z[x['rid']] = np.concatenate([(L[m, r] - len(x['prompt_ids']))[:, None], V[m, r]], 1).astype(np.float32)      # gen index, log p of </think> after the cut, its rank, full-softmax mass of doubt words, of but / however, entropy
    np.savez_compressed(out + '.smp.npz', **Z)
    if OPN: A_ = torch.stack(OPN).numpy(); assert len(A_) == len(L); np.savez_compressed(out + '.open.npz', **{x['rid']: A_[L[:, r] >= 0, r].astype(np.float32) for r, x in enumerate(ROWS) if r < L.shape[1]})


def build(model, tok, att, label, kv_pick, state, **k):
    eng, ctx = b0(model, tok, att, 'U' + (NAT or '8'), None, state, **k); print('[drv] KV', 'native ' + NAT if NAT else 'per span', flush=True)
    ATT[:] = list(eng.att); P28 = any(m.get('p28') for m in KV.values())
    if P28: import probe28; probe28.install_inner(eng, P.MF)
    smprec(eng, tok)
    if P28: V_ = [tok.convert_tokens_to_string([t]) for t in tok.convert_ids_to_tokens(list(range(len(tok))))]; probe28.install_outer(eng, ROWS, torch.tensor([i for i, t in enumerate(V_) if t.strip().lower() in DOUBT], device=eng.dev), os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/specs/tabkn.npz', EF.HP.hadamard)
    if FP16:
        st_ = eng.step; nn = [0]
        def half(sl, toks, m=None):
            for d in sl.state['S'].values():
                h = d['f32'].half(); d['f32'].copy_(h.float())
                if nn[0] % 512 == 0: assert bool(torch.isfinite(h).all()), 'FP16 overflow'
            if nn[0] == 1: assert all(int(d['mode'][r]) == 0 for d in sl.state['S'].values() for r, it in enumerate(sl.items) if it is not None), 'state is not exact'; print('[drv] state FP16, no codec', flush=True)
            nn[0] += 1; return st_(sl, toks, m)
        eng.step = half
    if any(m.get('read') for m in KV.values()): assert NAT == '16'; import read21; read21.install(eng, P.MF, EF.W, ROWS, KV, EF.HP.hadamard, fq)      # step 21
    if any(m.get('key29') for m in KV.values()): assert NAT == '16'; import key29; key29.install(eng, EF.W, ROWS, KV, EF.HP.hadamard, fq)
    if any(m.get('jb') for m in KV.values()) or os.environ.get('E572_JM'): assert not NAT; import jb; jb.install(eng, ROWS, KV, EI)      # step 30
    if os.environ.get('E572_PROF'): prof(eng)
    if NAT:
        if NAT == '16': import chunk169; assert chunk169.CK['w'] == 3; chunk169.CK['w'] = 16      # prompt read unquantized too
        if os.environ.get('E572_CHECK'): eng._pack_rows = checked(eng, eng._pack_rows)
        return eng, ctx
    import chunk169; eng._pack_rows = lambda sl: pack(eng, sl); eng._pack_rows = checked(eng, eng._pack_rows) if os.environ.get('E572_CHECK') else eng._pack_rows; pf, w3, k = eng.prefill, chunk169.CK['w'], [0]; assert w3 == 3
    def prefill(ids, *a, **kw):      # rows are admitted in order; while the prompt is read its cache is 3 bit in every run on record, unquantized for F
        r = k[0]; k[0] += 1; END[r] = eng._target(len(ids)); assert ids == ROWS[r]['prompt_ids']; chunk169.CK['w'] = 16 if KV[r]['kv'][0][1] >= 16 or KV[r].get('rd16') else w3
        try: return pf(ids, *a, **kw)
        finally: chunk169.CK['w'] = w3
    eng.prefill = prefill; st0 = eng.step
    def step(sl, toks, m=None):
        lg = st0(sl, toks, m)
        for r in [r for r in RAW if sl.items[r] is None or int(sl.lens[r]) >= KV[r]['L'] + KV[r]['P']]:      # at P: the blocks stored so far are written again from their raw values at the widths of kv2; the state keeps what it has
            Z = RAW.pop(r)
            if sl.items[r] is None: continue
            for (li, role), v in Z.items():
                Ly = sl.cache.layers[li]
                for o, X in v: T = sl.rows[r][li][0][sl.rows[r][li][2]][2]; put(Ly, r, role, 8, T, X.to(eng.dev), o, KV[r]['kv2'])
            N['swap', 0] = N.get(('swap', 0), 0) + 1
        for r in [r for r in DON if int(sl.lens[r]) == KV[r]['L'] + KV[r]['P'] and sl.items[r] is not None]:
            q = DON.pop(r); assert sl.items[q] is not None and int(sl.lens[q]) == int(sl.lens[r]) and sl.done[q] == sl.done[r] and all(sl.rows[q][i][2] == sl.rows[r][i][2] for i in eng.att), (r, q)
            for i in eng.att:
                for x in ('ak', 'av', 'wk', 'wv'): t = getattr(sl.cache.layers[i], x); N['donor differs', int(not torch.equal(t[r], t[q]))] = N.get(('donor differs', int(not torch.equal(t[r], t[q]))), 0) + 1; t[r].copy_(t[q]); assert torch.equal(t[r], t[q])
        return lg
    eng.step = step; return eng, ctx


EI.build = build
if os.environ.get('E572_FPW') == '1': l0_ = BR.lib97.load; BR.lib97.load = lambda *a_, **k_: l0_(fp=True); print('[drv] ORIGINAL weights', flush=True)      # step 7
if not NAT: P.ArenaLayer.put = put
if __name__ == '__main__': (DON.clear() if NAT else None); BR.main(); print('[drv] E-0573 check, relative error of lowered blocks (mean, max)', {k: (round(sum(v) / len(v), 4), round(max(v), 4), len(v)) for k, v in CHK.items()}) if CHK else None; print('[drv] E-0573 slope of the new on the old stored values (mean)', {k: round(sum(v) / len(v), 4) for k, v in SLP.items()}) if SLP else None; [print('[drv] E-0573 chain 4 > 3 > 2 against the 4-bit values', k, 'slope %.3f err %.4f blocks %d' % (sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v), len(v))) for k, v in sorted(WH.items(), key=str)]; print('[drv] E-0573 slope one inside the format against outside, share of energy: mean, max', sum(FMT) / len(FMT), max(FMT)) if FMT else None; [print('[drv] E-0573 row', ROWS[r]['rid'], 'budget MB', round(KV[r]['bud'] / 1e6, 1), 'peak MB', round(q['peak'] / 1e6, 2), 'steps down', q['n'], '(t, n4, n3, n2)', q['log'][::3], flush=True) for r, q in LV.items()]; smpsave(sys.argv[sys.argv.index('--out') + 1]); (sys.modules['probe28'].save(sys.argv[sys.argv.index('--out') + 1], ROWS) if 'probe28' in sys.modules else None); print('[drv] blocks x layers by role and width', {f'{a}{b}': c for (a, b), c in N.items()}, flush=True); print('[drv] slope on the true values, energy ratio, squared error / energy:', {f'{a}{b}' + (f'g{int(c)}' if c else ''): [round(float(q[0] / q[2]), 3), round(float(q[1] / q[2]), 3), round(float(q[3] / q[2]), 3)] for (a, b, c), q in ST.items()}, flush=True); assert not DON, DON; assert NAT or all(CNT.get(r, 0) == END[r] // 128 * 16 for r in END) and (NAT or len(END) == len(ROWS)), ('blocks not seen', [(r, CNT.get(r), END[r]) for r in END][:5]); assert NAT or all(AGED.get(r, 0) == max(0, (END[r] - KV[r]['age']) // 128) * 16 for r in KV if KV[r].get('age') and r in END), ('aged', AGED, END); print('[drv] blocks turned old:', sum(AGED.values()), flush=True); print('[drv] every stored block went through put():', sum(CNT.values()), flush=True); print('[drv] READBACK', CK, flush=True) if CK['n'] else None; print('DRV DONE', flush=True)
if __name__ == '__main__' and CK.get('kvarn'): print('[drv] 8-bit container on KVarN', {f'{a}{w}': dict(added_over_codec_error=q[0] / max(q[1], 1e-30), added_over_values=q[0] / q[2], codec_error_over_values=q[1] / q[2]) for (a, w), q in CK['kvarn'].items()}, flush=True)

if __name__ == '__main__' and FE: print('[drv] error energy over energy', {f'{a} {b}': round(float(q[0] / q[1]), 5) for (a, b), q in FE.items()}, flush=True)
if __name__ == '__main__' and CORR: print('[drv] share of the error common to two draws', {f'{a} {b}': round(float(q[0] / q[1]), 4) for (a, b), q in CORR.items()}, flush=True)
if __name__ == '__main__' and PAIR: print('[drv] pair share of block-mean errors, error energy', {f'{a} {b}': (round(float(q[0] / q[1]), 4), round(float(q[2] / q[3]), 4)) for (a, b), q in PAIR.items()}, flush=True)
if __name__ == '__main__' and 'key29' in sys.modules: sys.modules['key29'].save(sys.argv[sys.argv.index('--out') + 1])
if __name__ == '__main__' and 'read21' in sys.modules: sys.modules['read21'].save(sys.argv[sys.argv.index('--out') + 1])
if __name__ == '__main__' and 'q' in TKN: print('[drv] last layer value error by (dose, swap): energy of the mean kept, of the whole kept', {k: (round(float(v[1] / v[0]), 4), round(float(v[3] / v[2]), 4)) for k, v in TKN['q'].items()}, flush=True)
if __name__ == '__main__' and 'jb' in sys.modules: sys.modules['jb'].save(sys.argv[sys.argv.index('--out') + 1], ROWS)
if __name__ == '__main__' and SELF: print('[drv] step 35a last-layer block-mean value error kept, by row:', {ROWS[r]['rid']: round(float(q['m'][1] / q['m'][0].clamp_min(1e-30)), 4) for r, q in SELF.items() if float(q['m'][2])}, flush=True)

if __name__ == '__main__' and PQ: [print('[drv] PM-KVQ row', ROWS[r]['rid'], 'final', KV[r]['pmk'], 'peak MB', round(q['peak'] / 1e6, 2), '(t, layer, width)', q['log'], flush=True) for r, q in PQ.items()]

if __name__ == '__main__' and SGN: print('[drv] blocks coded with their own signs', len(SGN), 'coded in more than one arm', sum(v > 1 for v in SGN.values()), 'e.g.', list(SGN)[:2], flush=True)

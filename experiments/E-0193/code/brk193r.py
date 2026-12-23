"""brk193r.py: brk193 with ONE role narrowed. E193_ROLE = K | V | KV: at the switch only that role goes 3 -> 2 bit (old stored values and later writes), the other stays 3 bit. A diagnostic of the error's path, not a plan."""
import os, brk193 as B, packed98 as P, score98 as S8
import engine98f as EF
R = os.environ['E193_ROLE']; assert R in ('K', 'V', 'KV'); s0 = P.stages_of; C = {}


def stages_of(sp, Tcap):
    st, un = s0(sp, Tcap)
    if sp['kind'] == 'chain': st = [st[0]] + [(2 if 'K' in R else 3, 2 if 'V' in R else 3, T) for _, _, T in st[1:]]
    return st, un


P.stages_of = stages_of
for m in (EF, __import__('pack126'), __import__('engine98i')):
    if getattr(m, 'stages_of', None) is s0: m.stages_of = stages_of
if R == 'K': S8._fqV = lambda x, w: x            # pack126 passes K's width to both roles; V is only repacked at 3 bit
sm = EF.EngineF._pack_rows


def pack(s, sl):
    old = {r: [x[2] for x in sl.rows[r].values()] if isinstance(sl.rows[r], dict) else None for r in range(EF.MF) if sl.items[r] is not None}; sm(s, sl)
    for r, o in old.items():
        if o is not None and o != [x[2] for x in sl.rows[r].values()]: C[tuple(int(z) for z in sl.meta_h[0, r][:2])] = C.get(tuple(int(z) for z in sl.meta_h[0, r][:2]), 0) + 1


EF.EngineF._pack_rows = pack
if __name__ == '__main__': B.BR.main(); print(f'[brk193r] role {R}: rows switched, by (K width, V width) told to the attention: {C}', flush=True)

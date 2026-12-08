"""E-0049 fix round (audit_2, class D): byte-accounted GGA allocation.

Same per-head GGA costs (results/calib/alloc.json `gga_cost`, Eq. 5-8, unchanged) and the same two-stage plan
(Eq. 10 preliminary DP -> 32 FP16 pivots with the largest residual risk -> Eq. 11 DP over the other heads), but the
budget constraint counts the STORED bytes of every head as common49.q_state keeps them:
  INT b (b in 4,6,8): b*DK*DV code bits + FP16 scales R (one per key row) and c (one per value column)
  INT2              : 2*DK*DV code bits + FP16 R per key row AND 32-value group, + c per value column
  FP16 pivot        : 16*DK*DV bits, no scales (charged at its stored width, not as an INT8 slot)
Budget = the stored bits of uniform 4-bit (resp. 6-bit) over all 768 heads; constraint: total <= budget (D-006).
Writes results/calib/alloc_bytes.json (tables of the new arms + bits/value of every arm). CPU only, seconds."""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--calib", required=True)
ap.add_argument("--n_piv", type=int, default=32)
a = ap.parse_args()

AL = json.load(open(os.path.join(a.calib, "alloc.json")))
MENU_ALL = AL["menu"]                     # [2, 4, 6, 8] (columns of gga_cost)
REC, H = AL["rec_layers"], AL["heads"]
NL, U = len(REC), len(REC) * AL["heads"]
DK = DV = 128
C = np.array(AL["gga_cost"]).reshape(U, len(MENU_ALL))


def head_bits(b):
    if b == 16:
        return 16 * DK * DV
    r = DK * DV // 32 if b == 2 else DK
    return b * DK * DV + 16 * (r + DV)


UNIT = 2048
assert all(head_bits(b) % UNIT == 0 for b in (2, 4, 6, 8, 16))
UB = {b: head_bits(b) // UNIT for b in (2, 4, 6, 8, 16)}   # {2: 21, 4: 34, 6: 50, 8: 66, 16: 128}


def dp_le(Cm, menu, cap):
    """exact multiple-choice DP: min sum cost s.t. sum stored units <= cap (memory is an upper bound)."""
    n = Cm.shape[0]
    w = [UB[m] for m in menu]
    D = np.full(cap + 1, np.inf)
    D[0] = 0.0
    ch = np.zeros((n, cap + 1), dtype=np.int8)
    for u in range(n):
        nd = np.full(cap + 1, np.inf)
        for j, c in enumerate(w):
            cd = np.full(cap + 1, np.inf)
            cd[c:] = D[:-c] + Cm[u, j]
            bt = cd < nd
            nd[bt] = cd[bt]
            ch[u, bt] = j
        D = nd
    s = int(np.argmin(D))
    obj, used = float(D[s]), s
    out = []
    for u in range(n - 1, -1, -1):
        j = int(ch[u, s])
        out.append(menu[j])
        s -= w[j]
    assert s == 0
    out = np.array(out[::-1])
    assert sum(UB[int(x)] for x in out) == used <= cap
    return out, obj, used


def acct(bits):
    bits = np.asarray(bits).ravel()
    tot = sum(head_bits(int(b)) for b in bits)
    pay = sum((16 if b == 16 else int(b)) * DK * DV for b in bits)
    nv = len(bits) * DK * DV
    hist = {str(m): int((bits == m).sum()) for m in sorted(set(bits.tolist()))}
    return dict(payload=pay / nv, scale=(tot - pay) / nv, total=tot / nv, stored_bytes=tot // 8, hist=hist)


res = dict(unit_bits=UNIT, head_units=UB, alloc={}, pivots={}, objective={}, budget={}, accounting={})
for bbar, menu in ((4, [2, 4, 6, 8]), (6, [4, 6, 8])):
    cols = [MENU_ALL.index(m) for m in menu]
    Cm = C[:, cols]
    cap = U * UB[bbar]                                     # = stored bits of uniform bbar-bit / UNIT
    b0, obj0, used0 = dp_le(Cm, menu, cap)                 # Eq. 10, byte-accounted, no pivots
    r = Cm[np.arange(U), [menu.index(int(x)) for x in b0]]
    piv = np.argsort(-r, kind="stable")[: a.n_piv]         # largest residual risk (as calib.py)
    rest = np.setdiff1d(np.arange(U), piv)
    cap1 = cap - a.n_piv * UB[16]                          # pivots charged at FP16 stored width
    b1, obj1, used1 = dp_le(Cm[rest], menu, cap1)          # Eq. 11, byte-accounted
    full = np.zeros(U, dtype=int)
    full[rest] = b1
    full[piv] = 16
    res["alloc"][f"gga{bbar}_bm_eq"] = b0.reshape(NL, H).tolist()
    res["alloc"][f"gga{bbar}_bm"] = full.reshape(NL, H).tolist()
    res["pivots"][str(bbar)] = [[REC[int(p) // H], int(p) % H] for p in piv]
    res["objective"][str(bbar)] = dict(eq=obj0, piv=obj1 + 0.0, eq_units=used0, piv_units=used1 + a.n_piv * UB[16])
    res["budget"][str(bbar)] = dict(cap_units=cap, cap_bits_per_value=cap * UNIT / (U * DK * DV))
    # same objective of the nominal-budget plans (for reference)
    for nm in (f"gga{bbar}_eq", f"gga{bbar}"):
        bb = np.array(AL["alloc"][nm]).ravel()
        res["objective"][str(bbar)][nm] = float(sum(Cm[u, menu.index(int(bb[u]))] for u in range(U) if bb[u] != 16))
    res["same_as_nominal"] = res.get("same_as_nominal", {})
    for nm, old in ((f"gga{bbar}_bm_eq", f"gga{bbar}_eq"), (f"gga{bbar}_bm", f"gga{bbar}")):
        res["same_as_nominal"][nm] = bool(np.array_equal(np.array(res["alloc"][nm]), np.array(AL["alloc"][old])))
    res["same_pivots_as_nominal_" + str(bbar)] = sorted(map(tuple, res["pivots"][str(bbar)])) == sorted(
        map(tuple, AL["pivots"][str(bbar)]))

tables = {"uni4": [[4] * H] * NL, "uni6": [[6] * H] * NL}
for nb in ("4", "6"):
    pv = {tuple(x) for x in AL["pivots"][nb]}
    tables[f"uni{nb}p"] = [[16 if (l, h) in pv else int(nb) for h in range(H)] for l in REC]
tables.update({k: AL["alloc"][k] for k in ("gga4_eq", "gga4", "gga6_eq", "gga6")})
tables.update(res["alloc"])
for k, t in tables.items():
    res["accounting"][k] = acct(t)
json.dump(res, open(os.path.join(a.calib, "alloc_bytes.json"), "w"))
print("| arm | histogram | payload | scale | total bits/value |")
print("|---|---|---|---|---|")
for k in ("uni4", "gga4_bm_eq", "gga4_bm", "gga4_eq", "gga4", "uni4p", "uni6", "gga6_bm_eq", "gga6_bm", "gga6_eq",
          "gga6", "uni6p"):
    x = res["accounting"][k]
    print(f"| {k} | {x['hist']} | {x['payload']:.4f} | {x['scale']:.4f} | {x['total']:.4f} |")
print("objective", json.dumps(res["objective"]))
print("budget", res["budget"], "same_as_nominal", res["same_as_nominal"],
      "same pivots", res["same_pivots_as_nominal_4"], res["same_pivots_as_nominal_6"])

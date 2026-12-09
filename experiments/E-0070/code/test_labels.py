"""Unit tests of aggregate.labels / aggregate.claim on constructed tables (WIN, KILL, HOLD, negative T, edge cases).
usage: python code/test_labels.py <out json>"""
import json
import sys

import aggregate as A


def st(T, R, Fr, Fc):
    """each argument (lo, hi)."""
    return dict(T=dict(lo=T[0], hi=T[1]), R=dict(lo=R[0], hi=R[1]), F_rm=dict(lo=Fr[0], hi=Fr[1]),
                F_car=dict(lo=Fc[0], hi=Fc[1]))


CASES = [
    # name, stats, expected (pricing, carrier, no_tail)
    ("price_dominant", st((.010, .020), (.006, .012), (.55, .80), (.35, .60)), ("PRICE", "DOMINANT-KV", False)),
    ("price_recurrent", st((.010, .020), (.0025, .004), (.05, .20), (.00, .20)), ("PRICE", "RECURRENT", False)),
    ("price_redundant", st((.010, .020), (.0021, .004), (.10, .24), (.35, .50)), ("PRICE", "REDUNDANT", False)),
    ("price_mixed", st((.010, .020), (.004, .010), (.40, .70), (.20, .50)), ("PRICE", "MIXED", False)),
    ("noprice_T_hi_below", st((.0005, .0015), (.0001, .0012), (.2, .9), (.1, .8)), ("NO-PRICE", "MIXED", True)),
    ("noprice_R_hi_below", st((.004, .010), (.0002, .0019), (.0, .3), (.4, .7)), ("NO-PRICE", "MIXED", False)),
    ("unresolved_T_straddles", st((.001, .006), (.0025, .005), (.6, .9), (.4, .7)), ("UNRESOLVED", "DOMINANT-KV", False)),
    ("unresolved_R_straddles", st((.010, .020), (.0015, .006), (.5, .9), (.3, .7)), ("UNRESOLVED", "DOMINANT-KV", False)),
    ("negative_T", st((-.002, .001), (-.003, .002), (-5.0, 9.0), (-4.0, 6.0)), ("NO-PRICE", None, True)),
    ("T_lo_zero_exact", st((0.0, .003), (.0, .002), (.6, .9), (.4, .7)), ("UNRESOLVED", None, False)),
    ("boundary_Frm_lo_eq_.5", st((.01, .02), (.005, .01), (.5, .9), (.3, .7)), ("PRICE", "DOMINANT-KV", False)),
]


def main(out):
    res, ok = {}, True
    for name, s, exp in CASES:
        lab = A.labels(s)
        got = (lab["pricing"], lab["carrier"], lab["no_tail"])
        res[name] = dict(expected=exp, got=got, pass_=got == tuple(exp))
        ok &= got == tuple(exp)
    L = {n: A.labels(s) for n, s, _ in CASES}
    claims = [
        ("WIN", dict(pg19=L["price_dominant"], freelaw=L["price_dominant"]), ("WIN", 1, 0, None)),
        ("KILL", dict(pg19=L["noprice_T_hi_below"], freelaw=L["noprice_R_hi_below"]), ("KILL", 0, 1, None)),
        ("KILL_negative_T", dict(pg19=L["negative_T"], freelaw=L["noprice_T_hi_below"]), ("KILL", 0, 1, None)),
        ("HOLD_one_source", dict(pg19=L["price_dominant"], freelaw=L["noprice_T_hi_below"]), ("HOLD", 0, 0, None)),
        ("HOLD_price_not_dominant", dict(pg19=L["price_dominant"], freelaw=L["price_mixed"]),
         ("HOLD", 0, 0, "priceable but not dominant")),
        ("HOLD_unresolved", dict(pg19=L["unresolved_T_straddles"], freelaw=L["unresolved_R_straddles"]), ("HOLD", 0, 0, None)),
        ("HOLD_missing_source", dict(pg19=L["price_dominant"]), ("HOLD", 0, 0, None)),
    ]
    for name, lab, exp in claims:
        c = A.claim(lab)
        got = (c["verdict"], c["win"], c["kill"], c.get("note"))
        res["claim_" + name] = dict(expected=exp, got=got, pass_=got == exp)
        ok &= got == exp
    # exec_2 (launch_1 issues 3, 4): pricing only at W20_40; revival flag at W5_10; fractions omitted when T lo <= 0
    extra = []
    lab = A.labels(st((.0001, .0015), (.0001, .0012), (.6, .9), (.4, .7)), priced=False)
    extra.append(("unpriced_window_no_pricing", (lab["pricing"], lab["carrier"], lab["no_tail"]), (None, "DOMINANT-KV", None)))
    Tpos, Tneg = dict(lo=.0001, hi=.0015), dict(lo=-.0002, hi=.001)
    dk = A.labels(st((.0001, .0015), (.0001, .0012), (.6, .9), (.4, .7)), priced=False)
    mx = A.labels(st((.0001, .0015), (.0001, .0012), (.2, .9), (.4, .7)), priced=False)
    ng = A.labels(st((-.0002, .001), (-.001, .001), (-3, 3), (-3, 3)), priced=False)
    extra.append(("revival_both_dominant_below_tau", A.revival(dict(pg19=dk, freelaw=dk), dict(pg19=Tpos, freelaw=Tpos))["flag"], 1))
    extra.append(("revival_one_mixed", A.revival(dict(pg19=dk, freelaw=mx), dict(pg19=Tpos, freelaw=Tpos))["flag"], 0))
    extra.append(("revival_one_negative_T", A.revival(dict(pg19=dk, freelaw=ng), dict(pg19=Tpos, freelaw=Tneg))["flag"], 0))
    extra.append(("revival_missing_source", A.revival(dict(pg19=dk), dict(pg19=Tpos))["flag"], 0))
    s1 = A.strip_fractions(dict(T=dict(lo=-.001, hi=.001), R=dict(lo=0, hi=1), C=dict(lo=0, hi=1), F_rm={}, F_car={}))
    extra.append(("strip_fractions_T_lo_neg", ("F_rm" in s1, "F_car" in s1, "R" in s1, "C" in s1), (False, False, True, True)))
    s2 = A.strip_fractions(dict(T=dict(lo=.001, hi=.002), R={}, C={}, F_rm={}, F_car={}))
    extra.append(("strip_fractions_T_lo_pos_keeps", ("F_rm" in s2, "F_car" in s2), (True, True)))
    for name, got, exp in extra:
        res[name] = dict(expected=exp, got=got, pass_=got == exp)
        ok &= got == exp
    res["all_pass"] = bool(ok)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        print(k, v if k == "all_pass" else ("PASS" if v["pass_"] else f"FAIL {v}"))
    assert ok


if __name__ == "__main__":
    main(sys.argv[1])

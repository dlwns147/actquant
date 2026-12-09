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
    res["all_pass"] = bool(ok)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        print(k, v if k == "all_pass" else ("PASS" if v["pass_"] else f"FAIL {v}"))
    assert ok


if __name__ == "__main__":
    main(sys.argv[1])

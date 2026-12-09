"""E-0074 sanity tests (CPU): MATH scorer (boxed extraction, equivalence, typing), dev golds, U / F / S codec
(roundtrip pack = fake-quant output; measured bytes = formula; error falls with bits; F and S protect disjoint sets of
equal size; bytes <= the GGA@44+PW-S8 budget). Prints expected / actual / pass lines; ALL_PASS at the end."""
import json, os
import torch
import mathscore as M
import mathitems as I
import statecodecs as C

E = os.environ["E74"]; ok_all = True


def check(name, exp, act, passed):
    global ok_all
    ok_all &= bool(passed)
    print(f"{'PASS' if passed else 'FAIL'} | {name} | expected {exp} | actual {act}")


# scorer
cases = [("The answer is \\boxed{\\frac{5151}{50}}.", "\\tfrac{5151}{50}", True),
         ("so $\\boxed{(0, 10)}$", "(0,10)", True), ("\\boxed{0.5}", "\\frac12", True), ("\\boxed{1/2}", "\\frac{1}{2}", True),
         ("\\boxed{x = 3}", "3", True), ("\\boxed{10\\%}", "10", True), ("\\boxed{1,000}", "1000", True),
         ("\\boxed{\\dfrac{70}{333}}", "\\frac{70}{333}", True), ("\\boxed{\\sqrt{2}}", "\\sqrt2", True),
         ("\\boxed{4}", "15", False), ("\\boxed{\\frac{1}{3}}", "\\frac{1}{2}", False), ("no box 15", "15", False),
         ("a \\boxed{3} then \\boxed{\\begin{pmatrix} 4 \\\\ -3 \\end{pmatrix}}", "\\begin{pmatrix} 4 \\\\ -3 \\end{pmatrix}", True)]
for t, g, exp in cases:
    act = M.is_equiv(M.last_boxed(t), g)
    check(f"equiv {t[:40]!r} vs {g!r}", exp, act, act == exp)
dec = lambda ids: "".join({1: "x", 2: "\\boxed{15}", 3: "\\boxed{7}"}.get(i, "") for i in ids)
T, E_, P = M.THINK_END, M.IM_END, M.EOT
typing = [([1, 1, T, 2, E_], "correct"), ([1, 1, T, 3, E_], "wrong_answer"), ([1, 1, T, 1, E_], "no_boxed"),
          ([1, 1, 1, 1], "cap_open_think"), ([1, T, 2, 1], "cap_after_think"), ([1, 2, E_, P], "stop_open_think"),
          ([1, T, 2, E_], "cap_after_think")]   # last: EOS in the cap slot (cap 4) -> cap hit
for ids, exp in typing:
    act = M.score_ids(ids, "15", 4 if len(ids) == 4 else 8, dec)["ftype"]
    check(f"typing {ids}", exp, act, act == exp)
r = M.score_ids([1, 2, 1, 1], "15", 4, dec)
check("gold_boxed_in_think on capped open trace", True, r["gold_boxed_in_think"], r["gold_boxed_in_think"])
# dev golds
rows = I.load(I.dev_ids())
ng = sum(g is None for _, _, g, _, _ in rows)
check("dev items: 100 with a boxed gold, ids unique", "100 / 0 missing", f"{len(set(i for i, *_ in rows))} / {ng} missing",
      len(set(i for i, *_ in rows)) == 100 and ng == 0)
# codecs
torch.manual_seed(0)
plans = json.load(open(f"{E}/results/plans/plans.json"))
budget = plans["budget_bytes_gpw"]
sets = {}
for arm in ("U", "F", "S"):
    c = C.GGACodec(f"{E}/results/plans/{arm}.pt", "rtn", measure_at=0)
    S_ = torch.randn(2, 32, 128, 128) * torch.rand(1, 32, 128, 1)       # row-scaled heads
    out = c.quantize(S_, 0)
    m = c.measured[0]
    bits = c.plan[0][0]
    fbytes = sum(b * 2048 + 512 for b in bits.tolist()) * 2
    check(f"{arm}: pack/unpack == fake-quant (layer 0)", True, m["roundtrip_ok"], m["roundtrip_ok"])
    check(f"{arm}: measured bytes == formula (layer 0, B=2)", fbytes, m["bytes"], m["bytes"] == fbytes)
    err = ((out - S_).flatten(2).norm(dim=-1) / S_.flatten(2).norm(dim=-1)).mean(0)
    em = {b: float(err[bits == b].mean()) for b in sorted(set(bits.tolist()))}
    ks = sorted(em)
    check(f"{arm}: rel. error falls with bits {ks}", "decreasing", {k: round(v, 4) for k, v in em.items()},
          all(em[ks[i]] > em[ks[i + 1]] for i in range(len(ks) - 1)))
    bf = C.bytes_formula(c.plan)["bytes"]
    check(f"{arm}: total bytes <= GGA@44+PW-S8 budget", f"<= {budget:.0f}", f"{bf:.0f}", bf <= budget and bf >= 0.999 * budget)
    sets[arm] = {(l, h) for l, (b, _) in c.plan.items() for h in range(len(b)) if int(b[h]) == 8}
check("F and S: equal size, disjoint", "293 / 293 / overlap 0", f"{len(sets['F'])} / {len(sets['S'])} / overlap {len(sets['F'] & sets['S'])}",
      len(sets["F"]) == len(sets["S"]) and not (sets["F"] & sets["S"]))
print("ALL_PASS" if ok_all else "SOME_FAIL")

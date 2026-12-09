"""Constructed cases for scorer.score_ids (token ids; a toy decode maps ids < 1000 to chr codes)."""
import scorer as S

def dec(ids):
    return "".join(chr(i) if i < 1000 else {S.THINK_END: "</think>", S.IM_END: "", S.EOT: ""}.get(i, "?") for i in ids)

def t(s):
    return [ord(c) for c in s]

CAP = 64
cases = {
    "correct": (t("think 17") + [S.THINK_END] + t("so \\boxed{18}") + [S.IM_END] + [S.EOT] * 5, "correct"),
    # exec_2 fix 1: pad <|endoftext|> alone is not a stop -> no credit (no EOS within the cap)
    "pad_only_no_stop": (t("x") + [S.THINK_END] + t("18") + [S.EOT], "cap_after_think"),
    "pad_then_eos": (t("x") + [S.THINK_END] + t("18") + [S.EOT] + t(" \\boxed{18}") + [S.IM_END], "correct"),
    "boxed_in_thinking_only": (t("\\boxed{18}") + [S.THINK_END] + t("answer 7") + [S.IM_END], "wrong_number"),
    # exec_3: registered convention = last number after </think>, boxed or not
    "boxed17_then_final18": (t("x") + [S.THINK_END] + t("\\boxed{17}. Correction: the final answer is 18.") + [S.IM_END], "correct"),
    "boxed18_then_later36": (t("x") + [S.THINK_END] + t("\\boxed{18} which is half of 36") + [S.IM_END], "wrong_number"),
    "plain_last_number": (t("x") + [S.THINK_END] + t("5 apples, so 18") + [S.IM_END], "correct"),
    "comma_number": (t("x") + [S.THINK_END] + t("total 1,018") + [S.IM_END], "wrong_number"),
    "leading_point_18": (t("x") + [S.THINK_END] + t("My answer is .18") + [S.IM_END], "wrong_number"),
    "trailing_point_18": (t("x") + [S.THINK_END] + t("My answer is 18.") + [S.IM_END], "correct"),
    "percent_frac_nums": (t("x") + [S.THINK_END] + t("\\boxed{36/2}") + [S.IM_END], "correct"),
    # exec_5 (launch_4): currency-sign, undefined final token, exact equality, 1e400 (gold 18)
    "neg_currency": (t("x") + [S.THINK_END] + t("-$18") + [S.IM_END], "wrong_number"),
    "undefined_final_after_18": (t("x") + [S.THINK_END] + t("Estimate 18. Final answer: 1/0") + [S.IM_END], "wrong_number"),
    "near_18_not_equal": (t("x") + [S.THINK_END] + t("18.0000001") + [S.IM_END], "wrong_number"),
    "huge_1e400": (t("x") + [S.THINK_END] + t("1e400") + [S.IM_END], "wrong_number"),
    "no_number": (t("a") + [S.THINK_END] + t("none") + [S.IM_END], "no_number"),
    "stop_open_think": (t("\\boxed{18}") + [S.IM_END], "stop_open_think"),
    "cap_open_think": (t("y" * 70), "cap_open_think"),
    "cap_after_think": (t("y") + [S.THINK_END] + t("\\boxed{18}") + t("z" * 60), "cap_after_think"),
    "stop_after_cap": (t("y" * 10) + [S.THINK_END] + t("\\boxed{18}") + t("z" * 43) + [S.IM_END], "cap_after_think"),
    # EOS at index 63 = the cap slot (64th token): no credit (exec_2 fix 1); EOS at index 62: credited
    "stop_at_last_slot": (t("y" * 10) + [S.THINK_END] + t("\\boxed{18}") + t("z" * 42) + [S.IM_END], "cap_after_think"),
    "stop_one_before_last_slot": (t("y" * 10) + [S.THINK_END] + t("\\boxed{18}") + t("z" * 41) + [S.IM_END], "correct"),
}
ok = True
for k, (ids, want) in cases.items():
    r = S.score_ids(ids, "18", CAP, dec)
    good = r["ftype"] == want
    ok &= good
    print(f"{k:24s} want {want:16s} got {r['ftype']:16s} n={r['n_tokens']} eos_last={int(r['eos_in_last_slot'])} ans={r['answer']} {'OK' if good else 'FAIL'}")
print("ALL_PASS" if ok else "SOME_FAIL")

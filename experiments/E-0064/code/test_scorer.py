"""Constructed cases for scorer.score_ids (token ids; a toy decode maps ids < 1000 to chr codes)."""
import scorer as S

def dec(ids):
    return "".join(chr(i) if i < 1000 else {S.THINK_END: "</think>", S.IM_END: "", S.EOT: ""}.get(i, "?") for i in ids)

def t(s):
    return [ord(c) for c in s]

CAP = 64
cases = {
    "correct": (t("think 17") + [S.THINK_END] + t("so \\boxed{18}") + [S.IM_END] + [S.EOT] * 5, "correct"),
    "correct_eot_stop": (t("x") + [S.THINK_END] + t("18") + [S.EOT], "correct"),
    "boxed_in_thinking_only": (t("\\boxed{18}") + [S.THINK_END] + t("answer 7") + [S.IM_END], "wrong_number"),
    "no_number": (t("a") + [S.THINK_END] + t("none") + [S.IM_END], "no_number"),
    "stop_open_think": (t("\\boxed{18}") + [S.IM_END], "stop_open_think"),
    "cap_open_think": (t("y" * 70), "cap_open_think"),
    "cap_after_think": (t("y") + [S.THINK_END] + t("\\boxed{18}") + t("z" * 60), "cap_after_think"),
    "stop_after_cap": (t("y" * 10) + [S.THINK_END] + t("\\boxed{18}") + t("z" * 43) + [S.IM_END], "cap_after_think"),
    "stop_at_last_slot": (t("y" * 10) + [S.THINK_END] + t("\\boxed{18}") + t("z" * 42) + [S.IM_END], "correct"),
}
ok = True
for k, (ids, want) in cases.items():
    r = S.score_ids(ids, "18", CAP, dec)
    good = r["ftype"] == want
    ok &= good
    print(f"{k:24s} want {want:16s} got {r['ftype']:16s} n={r['n_tokens']} ans={r['answer']} {'OK' if good else 'FAIL'}")
print("ALL_PASS" if ok else "SOME_FAIL")

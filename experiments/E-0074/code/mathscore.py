"""E-0074 MATH scorer: E-0064's stop / think typing (scorer.score_ids logic: EOS <|im_end|> only, credit needs the EOS
strictly before slot `cap` and a </think> before it) with the answer = the LAST \\boxed{...} (or \\fbox{...}) of the text
after the first </think>, brace-matched. Equivalence: Hendrycks MATH `is_equiv` normalisation (strip_string: spaces,
\\left/\\right, units text, dfrac/tfrac->frac, \\frac12 -> \\frac{1}{2}, a/b -> \\frac{a}{b}, leading 0., trailing .0,
"x=" prefix, \\! , degrees, dollars, percent), then exact string match; else numeric match when both normalised strings
are one number / simple fraction (E-0064 Fraction tokens, exact). Types (cap_open_think typing kept):
  cap_open_think, cap_after_think, stop_open_think, no_boxed (stopped after </think>, no \\boxed), wrong_answer, correct."""
import re
from fractions import Fraction
import scorer as S64

THINK_END, IM_END, EOT = S64.THINK_END, S64.IM_END, S64.EOT


def last_boxed(text):
    if text is None:
        return None
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    if text[i:j].strip() not in ("\\boxed", "\\fbox"):           # "\boxed 5" form
        m = re.match(r"\\boxed\s+([^\s$]+)", text[i:])
        return m.group(1) if m else None
    d = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            d += 1
        elif text[k] == "}":
            d -= 1
            if d == 0:
                return text[j + 1:k]
    return None


def _fix_fracs(s):
    subs = s.split("\\frac"); new = subs[0]
    for sub in subs[1:]:
        new += "\\frac"
        if sub and sub[0] == "{":
            new += sub
        else:
            if len(sub) < 2:
                return s
            a, b = sub[0], sub[1]
            if b != "{":
                new += "{" + a + "}{" + b + "}" + sub[2:]
            else:
                new += "{" + a + "}" + b + sub[2:]
    return new


def _fix_a_slash_b(s):
    if len(s.split("/")) != 2:
        return s
    a, b = s.split("/")
    try:
        a, b = int(a), int(b)
        assert s == f"{a}/{b}"
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except Exception:
        return s


def _remove_right_units(s):
    if "\\text{ " in s:
        return s.split("\\text{ ")[0]
    return s


def _fix_sqrt(s):
    if "\\sqrt" not in s:
        return s
    sp = s.split("\\sqrt"); new = sp[0]
    for x in sp[1:]:
        new += "\\sqrt" + (x if x and x[0] == "{" else ("{" + x[0] + "}" + x[1:] if x else ""))
    return new


def strip_string(s):
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = _remove_right_units(s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if not s:
        return s
    if s[0] == ".":
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s).replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s).replace("\\mbox", "")
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)               # thousands commas
    s = re.sub(r"(\d+)\.0+$", r"\1", s)
    return s


def _num(s):
    t = S64.tokens(s)
    if len(t) == 1 and t[0][0].replace(" ", "") == s.replace(" ", "") and t[0][1] is not None:
        return t[0][1]
    return None


def is_equiv(a, g):
    if a is None or g is None:
        return False
    try:
        sa, sg = strip_string(a), strip_string(g)
    except Exception:
        return a == g
    if sa == sg:
        return True
    na, ng = _num(sa), _num(sg)
    return na is not None and ng is not None and na == ng


def score_ids(ids, gold, cap, decode):
    ids = list(ids)[:cap]
    stop_at = next((k for k, t in enumerate(ids) if t == IM_END), None)
    eos_last_slot = stop_at is not None and stop_at >= cap - 1
    if eos_last_slot:
        stop_at = None
    kept = ids if stop_at is None else ids[: stop_at + 1]
    body = kept if stop_at is None else kept[:-1]
    think_at = next((k for k, t in enumerate(body) if t == THINK_END), None)
    tail = decode(body[think_at + 1:]) if think_at is not None else None
    ans = last_boxed(tail) if tail is not None else None
    stopped, closed = stop_at is not None, think_at is not None
    if not stopped:
        ftype = "cap_after_think" if closed else "cap_open_think"
    elif not closed:
        ftype = "stop_open_think"
    elif ans is None:
        ftype = "no_boxed"
    else:
        ftype = "correct" if is_equiv(ans, gold) else "wrong_answer"
    # diagnostic only (never scored): gold present in the thinking trace as a boxed answer
    think_txt = decode(body[: think_at if think_at is not None else len(body)])
    gold_boxed_in_think = any(is_equiv(m, gold) for m in _all_boxed(think_txt)) if gold else False
    return {"ids": kept, "n_tokens": len(kept), "stopped": stopped, "think_closed": closed,
            "eos_in_last_slot": eos_last_slot, "think_end_pos": think_at, "n_think_end": body.count(THINK_END),
            "hit_cap": not stopped, "answer": ans, "correct": ftype == "correct", "ftype": ftype,
            "gold_boxed_in_think": gold_boxed_in_think}


def _all_boxed(text):
    out, i = [], 0
    while True:
        i = text.find("\\boxed{", i)
        if i < 0:
            return out
        d, j = 0, i + 6
        for k in range(j, min(len(text), j + 2000)):
            if text[k] == "{":
                d += 1
            elif text[k] == "}":
                d -= 1
                if d == 0:
                    out.append(text[j + 1:k]); break
        i += 7

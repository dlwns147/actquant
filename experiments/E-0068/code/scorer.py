"""E-0064 completion scorer (prereg code change iii), on generated token ids before any display truncation.
Stop event (exec_2 fix 1): the first tokenizer EOS <|im_end|> 248046 ONLY (generation stops on it alone). The pad
token <|endoftext|> 248044 is not a stop: if the model emits it, it is an ordinary body token (counted in n_pad_in_body);
after the EOS, generate() pads with it. The row is kept through the EOS.
Credit needs the EOS strictly BEFORE slot `cap` (0-based index <= cap - 2): an EOS landing in the last slot (index
cap - 1, i.e. the 4,096th token) is a cap hit, typed cap_* like no stop at all.
Correct only when: an EOS occurs before slot `cap`, </think> (248069) occurs before it,
and the final answer parsed from the text AFTER the first </think> (exec_4: the LAST number of that text by the one tokenizer below, boxed or not) equals the gold numerically (exact Fraction equality, exec_5). Everything else is wrong, typed:
  cap_open_think   no stop within the cap, no </think>
  cap_after_think  no stop within the cap, </think> emitted
  stop_open_think  stop emitted without a preceding </think> (not named in the prereg's four types; kept separate)
  no_number        stopped after </think>, no answer parsed
  wrong_number     stopped after </think>, parsed answer != gold
`answer_any` (diagnostic only, never scored) is extract_answer on the whole decoded text, as E-0054 / E-0063 stored."""
import re
from hybridquant.eval import extract_answer

from fractions import Fraction

# exec_4: ONE tokenizer for the final-answer number (replaces the hybridquant number regex). Alternatives, tried left to
# right at each position: LaTeX \frac / \dfrac / \tfrac{a}{b}; a/b; scientific (1.5e3, 1.5 x 10^3, 1.5 \times 10^{3});
# plain number. A number is: optional sign, digits with thousands commas (groups of exactly 3) or plain digits, optional
# decimal part ("18." trailing point and ".18" leading point both allowed). A sign counts only when it is not glued to
# a preceding letter / digit / closing bracket ("5-3" is 5 and 3). Currency, percent, units and text are skipped.
_D = r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d*)?|\.\d+"
_N = rf"(?:{_D})"
# exec_5: the sign may be followed by a currency symbol ("-$18", "-\$18" are -18); the sign condition is unchanged.
_SG = r"(?:(?<![\w)\]}.])[-+\u2212\u2013](?:\\?\$\s?)?)?"
_TOK = re.compile(
    rf"(?P<frac>{_SG}\s*\\[dt]?frac\s*\{{\s*(?P<fn>{_N})\s*\}}\s*\{{\s*(?P<fd>{_N})\s*\}})"
    rf"|(?P<slash>(?P<ss>{_SG})(?P<sn>{_N})\s?/\s?(?P<sd>{_N}))"
    rf"|(?P<sci>(?P<cs>{_SG})(?P<cm>{_N})\s*(?:[eE]\s*(?P<ce>[-+\u2212]?\d+)|(?:\\times|\\cdot|[x\u00d7*])\s*10\s*\^\s*\{{?\s*(?P<ce2>[-+\u2212]?\d+)\s*\}}?))"
    rf"|(?P<num>(?P<ns>{_SG})(?P<nv>{_N}))")
MAX_EXP = 10000   # |exponent| above this is an unparsable token (value None), never computed


def _fr(s):
    s = s.replace(",", "")
    if s.startswith("."): s = "0" + s
    if s.endswith("."): s = s[:-1]
    return Fraction(s)


def _sgn(s):
    return -1 if s and s[0] in "-\u2212\u2013" else 1


def tokens(text):
    """All numeric tokens of text, left to right: [(matched_string, Fraction or None, kind, match)]. A token whose value is
    undefined (zero denominator) or unparsable (exponent beyond MAX_EXP) keeps its position with value None."""
    out = []
    for m in _TOK.finditer(text):
        try:
            if m.group("frac"):
                kind = "latex_frac"; v = _sgn(m.group("frac").strip()) * _fr(m.group("fn")) / _fr(m.group("fd"))
            elif m.group("slash"):
                kind = "fraction"; v = _sgn(m.group("ss")) * _fr(m.group("sn")) / _fr(m.group("sd"))
            elif m.group("sci"):
                kind = "scientific"; e = int((m.group("ce") or m.group("ce2")).replace("\u2212", "-"))
                if abs(e) > MAX_EXP: raise ValueError("exponent")
                v = _sgn(m.group("cs")) * _fr(m.group("cm")) * Fraction(10) ** e
            else:
                kind = "plain"; v = _sgn(m.group("ns")) * _fr(m.group("nv"))
        except (ZeroDivisionError, ValueError):
            v = None
        out.append((m.group(0).strip(), v, kind, m))
    return out


def numbers(text):
    """[(matched_string, Fraction or None)] left to right."""
    return [(s, v) for s, v, _, _ in tokens(text)]


def last_number(text):
    """The registered convention: the LAST numeric token of the post-</think> text (no boxed priority), even when its value
    is undefined. Returns the matched string, or None."""
    n = numbers(text)
    return n[-1][0] if n else None


def number_value(text):
    n = numbers(text)
    return n[-1][1] if n else None


def equals_gold(ans, gold):
    """Exact Fraction equality of the final token of ans with the final token of gold; an undefined / unparsable token on
    either side is never equal. No float anywhere."""
    a, g = number_value(ans or ""), number_value(gold or "")
    return a is not None and g is not None and a == g

THINK_END = 248069
IM_END = 248046
EOT = 248044
STOP = (IM_END,)                     # exec_2 fix 1: EOS only


def score_ids(ids, gold, cap, decode):
    """ids: list[int] of generated tokens (may include padding after the stop). decode(list[int]) -> str."""
    ids = list(ids)[:cap]
    stop_at = next((k for k, t in enumerate(ids) if t in STOP), None)
    eos_last_slot = stop_at is not None and stop_at >= cap - 1
    if eos_last_slot:                 # EOS in the cap slot: no credit, treated as cap exhaustion
        stop_at = None
    kept = ids if stop_at is None else ids[: stop_at + 1]
    body = kept if stop_at is None else kept[:-1]
    think_at = next((k for k, t in enumerate(body) if t == THINK_END), None)
    tail = decode(body[think_at + 1:]) if think_at is not None else None
    ans = last_number(tail) if tail is not None else None
    stopped, closed = stop_at is not None, think_at is not None
    if not stopped:
        ftype = "cap_after_think" if closed else "cap_open_think"
    elif not closed:
        ftype = "stop_open_think"
    elif ans is None:
        ftype = "no_number"
    else:
        ftype = "correct" if equals_gold(ans, gold) else "wrong_number"
    return {"ids": kept, "n_tokens": len(kept), "stopped": stopped, "stop_token": kept[-1] if stopped else None,
            "think_closed": closed, "eos_in_last_slot": eos_last_slot,
            "n_pad_in_body": body.count(EOT), "think_end_pos": think_at, "n_think_end": body.count(THINK_END),
            "hit_cap": not stopped, "answer": ans, "correct": ftype == "correct", "ftype": ftype,
            "answer_any": extract_answer(decode(body))}

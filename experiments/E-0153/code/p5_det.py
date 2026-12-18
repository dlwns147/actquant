"""E-0153 p5 detectors (fixed before any capped row is read). Needs scorer.py (E-0064) and mathscore.py (E-0074) in the same folder.
A = first \\boxed{} / \\fbox{} (anywhere in the text) whose content mathscore.is_equiv accepts against gold.
B = first conclusion statement (phrase list CONC) whose value is accepted.  ANY = first boxed or conclusion statement with a parsable value (right or wrong)."""
import re, sys
import mathscore as M
CONC = re.compile(r"(?:final\s+answer|the\s+answer|answer|result|solution)\s*(?:is|are|will\s+be|should\s+be|=|:|is\s*:)\s*|(?:is|are)\s+therefore\s*|(?:we\s+get|we\s+obtain|we\s+find|so\s+we\s+have|thus\s+we\s+have)\s*[:,]?\s*", re.I)
CONC_EXTRA = []   # filled by calibration (own frequent forms)
def boxed_all(text):
    out = []; i = 0
    while True:
        m = re.search(r"\\(?:boxed|fbox)\s*\{", text[i:])
        if not m: return out
        s = i + m.start(); j = i + m.end() - 1; d = 0; e = None
        for k in range(j, min(len(text), j + 3000)):
            c = text[k]
            if c == "{": d += 1
            elif c == "}":
                d -= 1
                if d == 0: e = k; break
        if e is not None: out.append((s, text[j + 1:e]))
        i = s + 6
def clean_val(v):
    v = v.strip()
    v = re.sub(r"^[\*\s]+", "", v)
    m = re.match(r"\\boxed\s*\{", v)
    if m:
        b = boxed_all(v); 
        if b: return b[0][1]
    if v.startswith("$$"): v = v[2:]
    for o, c in (("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if v.startswith(o):
            v = v[len(o):]; k = v.find(c); v = v if k < 0 else v[:k]; break
    else:
        k = re.search(r"\*\*|\n|(?<=[a-z0-9\)\}])\.(?:\s|$)|,\s+(?:which|so|and|since|because)\b|\s+(?:cm|units|square|degrees|dollars|inches|meters)\b", v)
        if k: v = v[:k.start()]
        v = v.replace("$", "")
    v = v.strip().rstrip(".").strip().strip("*").strip()
    if len(v) > 80: return None
    return v or None
def conc_all(text):
    """[(char_pos, value)] of conclusion statements (not boxed ones)"""
    out = []
    for m in CONC.finditer(text):
        v = clean_val(text[m.end():m.end() + 200])
        if v: out.append((m.start(), v))
    return out
def ok(v, gold):
    try: return M.is_equiv(v, gold)
    except Exception: return False
def cands(text):
    """list of (pos, value, kind) sorted by pos; kind 'A' boxed or 'B' conclusion"""
    c = [(p, v, 'A') for p, v in boxed_all(text)] + [(p, v, 'B') for p, v in conc_all(text)]
    return sorted(c)
def first_hit(cs, gold, kinds='AB'):
    for p, v, k in cs:
        if k in kinds and ok(v, gold): return p
    return None
def atype(g):
    try: s = M.strip_string(g)
    except Exception: s = g
    return 'int' if re.fullmatch(r"-?\d+", s) else 'oth'
